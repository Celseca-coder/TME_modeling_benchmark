"""Monte Carlo Shapley instance importance for Attention MIL bags."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from benchmark.models.attention_mil import AttentionMILModel


def _encode_bag(model: AttentionMILModel, bag: np.ndarray) -> tuple[torch.Tensor, int]:
    """Encode each window once. The last row is the scaled zero vector used for an empty coalition."""
    raw = np.asarray(bag, dtype=np.float32)
    raw = np.where(np.isnan(raw), model._median[None, :], raw)
    scaled = (raw - model._mean[None, :]) / model._std[None, :]
    zero = (np.zeros((1, raw.shape[1]), dtype=np.float32) - model._mean[None, :]) / model._std[None, :]
    x = np.concatenate([scaled, zero], axis=0)
    t = torch.as_tensor(x, dtype=torch.float32, device=model.device_)
    with torch.inference_mode():
        h = model._net.encoder(t)
    return h, int(len(raw))


def _batched_proba(
    model: AttentionMILModel,
    h: torch.Tensor,
    coalitions: list[np.ndarray],
    chunk: int = 512,
) -> np.ndarray:
    """Positive-class probability for many coalitions. Padded rows are masked out of the softmax."""
    net = model._net
    out = np.empty(len(coalitions), dtype=np.float64)
    pos = model._positive_index()
    with torch.inference_mode():
        for start in range(0, len(coalitions), chunk):
            block = coalitions[start:start + chunk]
            width = max(len(c) for c in block)
            idx = np.zeros((len(block), width), dtype=np.int64)
            mask = np.zeros((len(block), width), dtype=bool)
            for i, c in enumerate(block):
                idx[i, :len(c)] = c
                mask[i, :len(c)] = True
            idx_t = torch.as_tensor(idx, device=h.device)
            mask_t = torch.as_tensor(mask, device=h.device)
            gathered = h[idx_t]
            logits = net.attn_w(
                torch.tanh(net.attn_v(gathered)) * torch.sigmoid(net.attn_u(gathered))
            ).squeeze(-1)
            logits = logits.masked_fill(~mask_t, torch.finfo(logits.dtype).min)
            weights = torch.softmax(logits, dim=1) * mask_t
            pooled = torch.sum(weights.unsqueeze(-1) * gathered, dim=1)
            head = net.head(pooled)
            # 二分类时只输出一个logit
            if head.shape[-1] == 1:
                prob = torch.sigmoid(head[:, 0])
            else:
                '''
                head = [2.0]
                p1 = sigmoid(2.0) = 0.881
                返回 [1 - 0.881, 0.881] = [0.119, 0.881]
                '''
                prob = torch.softmax(head, dim=-1)[:, pos]
            out[start:start + len(block)] = prob.detach().cpu().numpy()
    return out


def _shap_sequential(
    model: AttentionMILModel,
    bag: np.ndarray,
    players: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Original one-coalition forward. Used when max_instances subsamples bags."""
    n = int(len(bag))
    phi = np.zeros(n, dtype=float)
    dim = bag.shape[1]
    empty = np.zeros((1, dim), dtype=np.float32)
    for w in players:
        others = [i for i in range(n) if i != int(w)]
        acc = 0.0
        for _ in range(n_samples):
            k = int(rng.integers(0, len(others) + 1)) if others else 0
            s = rng.choice(others, size=k, replace=False) if k else np.array([], dtype=int)
            bag_s = bag[s] if len(s) else empty
            bag_sw = bag[np.append(s, int(w))]
            acc += model.positive_proba(bag_sw) - model.positive_proba(bag_s)
        phi[int(w)] = acc / n_samples
    return phi


def shap_window_importance(
    model: AttentionMILModel,
    bag: np.ndarray,
    n_samples: int = 32,
    seed: int = 0,
    top_m: int | None = None,
    labeled: np.ndarray | None = None,
) -> np.ndarray:
    """Players = rows of bag. Returns phi, shape (n_windows,)."""
    rng = np.random.default_rng(seed)
    n = int(len(bag))
    phi = np.zeros(n, dtype=float)
    if n == 0:
        return phi
    players = np.arange(n, dtype=int)
    if labeled is not None:
        players = players[np.asarray(labeled, dtype=bool)]
    if top_m is not None and n > top_m:
        feat = pd.DataFrame({"bag": [bag]})
        attn = model.attention_weights(feat)[0]
        players = np.argsort(-attn)[:top_m]
    if model.max_instances:
        return _shap_sequential(model, bag, players, n_samples, rng)

    model._net.eval()
    h, empty_i = _encode_bag(model, bag)
    coalitions: list[np.ndarray] = []
    owners: list[int] = []
    for w in players:
        others = [i for i in range(n) if i != int(w)]
        for _ in range(n_samples):
            k = int(rng.integers(0, len(others) + 1)) if others else 0
            s = rng.choice(others, size=k, replace=False) if k else np.array([], dtype=int)
            if k == 0:
                coalitions.append(np.array([empty_i], dtype=np.int64))
                coalitions.append(np.array([int(w)], dtype=np.int64))
            else:
                coalitions.append(np.asarray(s, dtype=np.int64))
                coalitions.append(np.append(s, int(w)).astype(np.int64, copy=False))
            owners.append(int(w))
    if not coalitions:
        return phi
    prob = _batched_proba(model, h, coalitions)
    for i, w in enumerate(owners):
        phi[w] += prob[2 * i + 1] - prob[2 * i]
    for w in players:
        phi[int(w)] /= n_samples
    return phi


def feature_shap_vectors(
    model,
    features: pd.DataFrame,
    *,
    background: pd.DataFrame | None = None,
    n_samples: int = 16,
    seed: int = 0,
) -> np.ndarray:
    """Per-window feature-attribution vectors ``phi_i`` of shape ``(N, F)`` for a tabular model.

    For ``RandomForestModel`` (or any ``_TabularModel`` exposing ``_clf``,
    ``_keep``, ``_prep_pred``, and ``classes_``), uses ``shap.TreeExplainer``
    when the optional ``shap`` package is installed, and otherwise falls back
    to deterministic Monte Carlo permutation feature Shapley values on the
    preprocessed feature matrix (zero external dependencies).
    """
    n_rows = int(len(features))
    keep = list(model._keep)
    n_feat = int(len(keep))
    if n_rows == 0 or n_feat == 0:
        return np.zeros((n_rows, n_feat), dtype=np.float64)

    x_mat = np.asarray(model._prep_pred(features), dtype=np.float64)
    classes = list(model.classes_)
    if 1 in classes:
        pos_col = classes.index(1)
    elif 1.0 in classes:
        pos_col = classes.index(1.0)
    else:
        pos_col = len(classes) - 1

    try:
        import shap  # type: ignore[import-not-found]

        explainer = shap.TreeExplainer(model._clf)
        raw = explainer.shap_values(x_mat)
        if isinstance(raw, list):
            arr = np.asarray(raw[pos_col], dtype=np.float64)
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, pos_col]
        if arr.shape == (n_rows, n_feat):
            return arr
    except Exception:
        pass

    bg_source = x_mat if background is None or len(background) == 0 else np.asarray(model._prep_pred(background), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    n_bg = int(bg_source.shape[0])
    samples = max(int(n_samples), 1)
    phi = np.zeros((n_rows, n_feat), dtype=np.float64)
    for _ in range(samples):
        bg_idx = rng.integers(0, n_bg, size=n_rows)
        current = bg_source[bg_idx].copy()
        prev = np.asarray(model._clf.predict_proba(current), dtype=np.float64)[:, pos_col]
        order = rng.permutation(n_feat)
        for feat_idx in order:
            j = int(feat_idx)
            current[:, j] = x_mat[:, j]
            nxt = np.asarray(model._clf.predict_proba(current), dtype=np.float64)[:, pos_col]
            phi[:, j] += nxt - prev
            prev = nxt
    phi /= float(samples)
    return phi


def load_rf_feature_shap_from_checkpoints(
    checkpoint_dir: str | Path,
    windows: pd.DataFrame,
    *,
    region_to_fold: dict[str, int] | None = None,
    y_r: pd.Series | None = None,
    n_splits: int = 5,
    n_samples: int = 16,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute out-of-fold per-window feature SHAP vectors from saved RF fold checkpoints."""
    import re
    from pathlib import Path

    from benchmark.models.forest import RandomForestModel
    from benchmark.motifs.prototype_learning import _load_torch_payload, _resolve_protomil_folds

    ckpt_root = Path(checkpoint_dir)
    if not ckpt_root.is_dir():
        raise FileNotFoundError(f"RF checkpoint directory not found: {ckpt_root}")
    fold_re = re.compile(r"^fold(\d+)\.pt$")
    payloads: dict[int, dict] = {}
    for path in sorted(ckpt_root.glob("fold*.pt")):
        hit = fold_re.match(path.name)
        if hit is None:
            continue
        payload = _load_torch_payload(path)
        if payload.get("kind") != "rf":
            raise ValueError(f"Expected kind='rf' in {path}, got {payload.get('kind')!r}")
        payloads[int(hit.group(1))] = payload
    if not payloads:
        raise FileNotFoundError(f"No RF fold*.pt checkpoints found in {ckpt_root}")

    all_features: list[str] = []
    seen: set[str] = set()
    models: dict[int, RandomForestModel] = {}
    for fold_idx, payload in sorted(payloads.items()):
        model = RandomForestModel.from_payload(payload)
        models[fold_idx] = model
        for col in model._keep:
            if col not in seen:
                seen.add(col)
                all_features.append(str(col))

    out_meta = pd.DataFrame(index=windows.index)
    if "unit_id" in windows.columns:
        out_meta["unit_id"] = windows["unit_id"].astype(str)
    elif {"region_id", "window_id"} <= set(windows.columns):
        out_meta["region_id"] = windows["region_id"].astype(str)
        out_meta["window_id"] = windows["window_id"].astype(int)
        out_meta["unit_id"] = out_meta["region_id"] + "::" + out_meta["window_id"].astype(str)

    if len(windows) == 0:
        for col in all_features:
            out_meta[f"shap_{col}"] = np.zeros(0, dtype=np.float64)
        return out_meta

    fold_assignments = _resolve_protomil_folds(
        windows,
        payloads,
        region_to_fold=region_to_fold,
        y_r=y_r,
        n_splits=n_splits,
        seed=seed,
    )
    mat = np.full((len(windows), len(all_features)), np.nan, dtype=np.float64)
    col_pos = {name: idx for idx, name in enumerate(all_features)}
    for fold_idx, model in sorted(models.items()):
        positions = np.flatnonzero(fold_assignments == float(fold_idx))
        if positions.size == 0:
            continue
        sub = windows.iloc[positions]
        train_positions = np.flatnonzero(
            np.isfinite(fold_assignments) & (fold_assignments != float(fold_idx))
        )
        bg = windows.iloc[train_positions] if train_positions.size else sub
        vals = feature_shap_vectors(
            model,
            sub,
            background=bg,
            n_samples=n_samples,
            seed=int(seed) + int(fold_idx),
        )
        for local_j, col_name in enumerate(model._keep):
            mat[positions, col_pos[str(col_name)]] = vals[:, local_j]

    for j, col in enumerate(all_features):
        out_meta[f"shap_{col}"] = mat[:, j]
    return out_meta.reset_index(drop=True)
