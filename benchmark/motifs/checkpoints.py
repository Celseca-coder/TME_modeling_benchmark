"""Save one trained fold so a later run can reload it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


SCORE_TAG = "full+loo"


def score_tag_matches(directory: str | Path | None) -> bool:
    """True when a saved fold was trained for the current full-window and LOO scores."""
    if directory is None:
        return False
    files = sorted(Path(directory).glob("fold*.pt"))
    if not files:
        return False
    try:
        payload = torch.load(files[0], map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(files[0], map_location="cpu")
    return isinstance(payload, dict) and payload.get("score") == SCORE_TAG


def save_fold(directory: str | Path | None, fold: int, payload: dict) -> Path | None:
    """Write ``fold{k}.pt``. ``directory is None`` leaves the model unsaved."""
    if directory is None:
        return None
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"fold{int(fold)}.pt"
    torch.save(payload, path)
    return path


def mil_payload(kind: str, model) -> dict:
    """Weights plus the train-set scaler for an attention-family model."""
    return {
        "kind": kind,
        "state_dict": {key: value.detach().cpu() for key, value in model._net.state_dict().items()},
        "median": np.asarray(model._median),
        "mean": np.asarray(model._mean),
        "std": np.asarray(model._std),
        "input_dim": int(model._input_dim),
        "classes": np.asarray(model.classes_),
        "hidden_dim": int(model.hidden_dim),
        "attention_dim": int(model.attention_dim),
        "dropout": float(model.dropout),
        "seed": int(model.seed),
        "lr": float(model.lr),
        "weight_decay": float(getattr(model, "weight_decay", 0.0)),
        "l1_lambda": float(getattr(model, "l1_lambda", 0.0)),
        "loss": "bce_l1" if kind == "l1_mil" else "bce",
        "score": "full+loo",
    }


def protomil_payload(model) -> dict:
    """Weights, prototypes, and the train-set scaler for one ProtoMIL fold."""
    return {
        "kind": "protomil",
        "state_dict": {key: value.detach().cpu() for key, value in model._net.state_dict().items()},
        "median": np.asarray(model._median),
        "mean": np.asarray(model._mean),
        "std": np.asarray(model._std),
        "input_dim": int(model._input_dim),
        "classes": np.asarray(model.classes_),
        "seed": int(model.seed),
        "lr": float(model.lr),
        "weight_decay": float(model.weight_decay),
        "epochs": int(model.epochs),
        "patience": int(model.patience),
        "loss": "ce_clst_sep",
        "score": "contribution+loo",
    }


def mlp_payload(model) -> dict:
    """Weights plus the columns kept after the variance filter."""
    return {
        "kind": "mlp",
        "state_dict": {key: value.detach().cpu() for key, value in model._net.state_dict().items()},
        "columns": list(model._columns),
        "keep": np.asarray(model._keep),
        "median": np.asarray(model._median),
        "mean": np.asarray(model._mean),
        "std": np.asarray(model._std),
        "classes": np.asarray(model.classes_),
        "hidden_dim": int(model.hidden_dim),
        "dropout": float(model.dropout),
        "seed": int(model.seed),
        "lr": float(model.lr),
        "l1_lambda": float(model.l1_lambda),
        "loss": "bce",
        "score": "full+loo",
    }


def rf_payload(model) -> dict:
    """The fitted forest and the tabular preprocessor. Stored with torch.save."""
    return {
        "kind": "rf",
        "classifier": model._clf,
        "median": model._median,
        "keep": list(model._keep),
        "scaler_mean": np.asarray(model._scaler.mean_),
        "scaler_scale": np.asarray(model._scaler.scale_),
        "classes": np.asarray(model.classes_),
        "seed": int(model.seed),
        "n_estimators": int(model.n_estimators),
        "max_features": model.max_features,
        "class_weight": model.class_weight,
        "target": "Y_r",
    }


def rf_target_matches(directory: str | Path | None, target: str = "Y_r") -> bool:
    """True when a saved forest was trained on this label, currently the bag label."""
    if directory is None:
        return False
    files = sorted(Path(directory).glob("fold*.pt"))
    if not files:
        return False
    try:
        payload = torch.load(files[0], map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(files[0], map_location="cpu")
    return isinstance(payload, dict) and payload.get("target") == target


def window_gnn_payload(model) -> dict:
    """Stage-1 weights for ``window_gnn``. ``φ`` is fit per region and is not stored.

    # TODO: kind="window_gnn", state_dict of model._net, median/mean/std,
    #       input_dim, hidden_dim, n_layers, lr, weight_decay, seed, classes.
    #       score tag must not be "full+loo". φ is the saved score.
    #       Suggested tag: score="phi".
    # TODO: LOO is not a head of this checkpoint. It is
    #       gnn_explainer.leave_one_out_windows, written as its own column.
    """
    if model._net is None:
        raise RuntimeError("Cannot save payload: Model has not been fitted.")
    payload = {
        # 1. Checkpoint identity / Tags
        "kind": "window_gnn",
        "score": "phi",  # 显式标明这个模型的打分机制是 Stage-2 的 Explainer (phi)，而不是 LOO (Leave-One-Out)
        
        # 2. PyTorch GNN State
        # 注意：一定要用 .cpu() 把权重从 GPU 拉回内存，防止反序列化时因为设备不匹配报错
        "state_dict": {k: v.cpu() for k, v in model._net.state_dict().items()},
        
        # 3. Data Preprocessing Scalers (保证验证/测试集预处理与训练集严丝合缝)
        "median": model._median,
        "mean": model._mean,
        "std": model._std,
        "classes": model.classes_,
        
        # 4. Hyperparameters (用于在推理阶段准确地重新实例化模型)
        "input_dim": model._input_dim,
        "hidden_dim": model.hidden_dim,
        "n_layers": model.n_layers,
        "lr": model.lr,
        "weight_decay": model.weight_decay,
        "seed": model.seed,
    }
    
    return payload


def window_gnn_tag_matches(directory: str | Path | None) -> bool:
    """True when fold0 was saved by ``window_gnn_payload``, not by cell-level SPACE-GM.

    # TODO: load the first fold*.pt and require kind=="window_gnn" and score=="phi".
    #       A missing directory or a foreign checkpoint returns False so the
    #       driver retrains instead of skipping.
    """
    if directory is None:
        return False
        
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return False
        
    # 获取所有的折数检查点（如 fold0.pt, fold_1.pt 等）
    fold_files = list(dir_path.glob("fold*.pt"))
    if not fold_files:
        return False
        
    # TODO: load the first fold*.pt
    # 只要第一折（或者找到的第一个有效文件）匹配即可代表整个目录的训练类型
    first_fold_file = sorted(fold_files)[0]
    
    try:
        # TODO: require kind=="window_gnn" and score=="phi"
        # map_location="cpu" 确保即使在没有 GPU 的机器上做校验也不会崩溃
        # weights_only=False 因为我们 Payload 里面存了 Numpy Array 等非 Tensor 结构
        payload = torch.load(first_fold_file, map_location="cpu", weights_only=False)
        
        if not isinstance(payload, dict):
            return False
            
        is_window_gnn = payload.get("kind") == "window_gnn"
        is_phi_score = payload.get("score") == "phi"
        
        return is_window_gnn and is_phi_score
        
    except Exception:
        # TODO: a foreign checkpoint or corrupted file returns False 
        # 截获任何读取错误（比如文件损坏、无法用 torch 加载的其他二进制文件），并返回 False 触发 Driver 重新训练
        return False


def gradcam_payload(model) -> dict:
    """CNN weights for Grad-CAM. The map is recomputed at score time."""
    if model._net is None:
        raise RuntimeError("Cannot save payload: Model has not been fitted.")
    return {
        "kind": "window_cnn",
        "score": "gradcam+loo",
        "state_dict": {key: value.detach().cpu() for key, value in model._net.state_dict().items()},
        "median": model._median,
        "mean": model._mean,
        "std": model._std,
        "classes": model.classes_,
        "input_dim": model._input_dim,
        "hidden_dim": model.hidden_dim,
        "n_layers": model.n_layers,
        "lr": model.lr,
        "weight_decay": model.weight_decay,
        "seed": model.seed,
    }


def gradcam_tag_matches(directory: str | Path | None) -> bool:
    """True when the fold file is this CNN, not another window model."""
    if directory is None:
        return False
    files = sorted(Path(directory).glob("fold*.pt"))
    if not files:
        return False
    try:
        payload = torch.load(files[0], map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(files[0], map_location="cpu")
    except Exception:
        return False
    return (
        isinstance(payload, dict)
        and payload.get("kind") == "window_cnn"
        and payload.get("score") == "gradcam+loo"
    )
