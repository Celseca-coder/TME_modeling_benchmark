"""ProtoMIL on window-feature bags.

One region is one bag. Each window vector is one instance. The trunk maps that
vector to M part rows, prototypes are one block per region label, and the bag
logit is a gated pool of prototype similarities. The window score is the
window's share of the positive-class logit gap.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from .base import RegionModel

N_PARTS = 4
WIDTH = 64
PART_DIM = 32
ATTN_DIM = 32
N_PROTO = 5
EPS = 1e-4
LAMBDA_CLST = 0.8
LAMBDA_SEP = 0.08
PROJECTION_INTERVAL = 10


class _ProtoMILNet(nn.Module):
    """f_conv, class prototypes, gated attention, and the two-class head."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.n_parts = N_PARTS
        self.n_proto = N_PROTO
        self.eps = EPS
        self.lambda_clst = LAMBDA_CLST
        self.lambda_sep = LAMBDA_SEP
        self.fc1 = nn.Linear(input_dim, WIDTH)
        self.fc2 = nn.Linear(WIDTH, WIDTH)
        self.lift = nn.Linear(WIDTH, N_PARTS * WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.emit = nn.Linear(WIDTH, PART_DIM)
        self.prototypes = nn.Parameter(torch.zeros(2 * N_PROTO, PART_DIM))
        self.attn_v = nn.Linear(2 * N_PROTO, ATTN_DIM, bias=False)
        self.attn_u = nn.Linear(2 * N_PROTO, ATTN_DIM, bias=False)
        self.attn_w = nn.Linear(ATTN_DIM, 1, bias=False)
        self.head = nn.Linear(2 * N_PROTO, 2)

    def parts(self, bag: torch.Tensor) -> torch.Tensor:
        """Part rows of one bag, shape ``(n, M, D)``, each entry in ``(0, 1)``."""
        hidden = torch.relu(self.fc2(torch.relu(self.fc1(bag))))
        slots = self.lift(hidden).reshape(bag.shape[0], self.n_parts, WIDTH)
        mixed = torch.relu(self.mix(slots))
        return torch.sigmoid(self.emit(mixed))

    def similarities(self, parts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``h`` of shape ``(n, |P|)`` and squared distances ``(n, M, |P|)``."""
        delta = parts[:, :, None, :] - self.prototypes[None, None, :, :]
        dist = delta.square().sum(dim=-1)
        match = torch.log((dist + 1.0) / (dist + self.eps))
        return match.max(dim=1).values, dist

    def attend(self, hidden: torch.Tensor):
        """Gated attention over prototype similarities. Returns logits, weights, energy."""
        energy = self.attn_w(
            torch.tanh(self.attn_v(hidden)) * torch.sigmoid(self.attn_u(hidden))
        ).squeeze(-1)
        weights = torch.softmax(energy, dim=0)
        pooled = (weights[:, None] * hidden).sum(dim=0)
        return self.head(pooled), weights, energy

    def bag_loss(self, bag: torch.Tensor, label: int) -> torch.Tensor:
        """One region's ``L_CE + λ1 L_Clst + λ2 L_Sep``."""
        parts = self.parts(bag)
        hidden, dist = self.similarities(parts)
        logits, weights, _ = self.attend(hidden)
        target = torch.tensor([label], device=bag.device)
        ce = nn.functional.cross_entropy(logits.unsqueeze(0), target)
        nearest = dist.min(dim=1).values
        if label == 0:
            own = nearest[:, : self.n_proto].min(dim=1).values
            other = nearest[:, self.n_proto :].min(dim=1).values
        else:
            own = nearest[:, self.n_proto :].min(dim=1).values
            other = nearest[:, : self.n_proto].min(dim=1).values
        count = bag.shape[0]
        cluster = (weights * own).sum() / count
        separation = -(weights * other).sum() / count
        return ce + self.lambda_clst * cluster + self.lambda_sep * separation

    def contribution(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``s_i = a_i h_i·(w_1 - w_0)`` and the two-class logits."""
        hidden, _ = self.similarities(self.parts(bag))
        logits, weights, _ = self.attend(hidden)
        direction = self.head.weight[1] - self.head.weight[0]
        return weights * (hidden @ direction), logits

    def leave_one_out(self, bag: torch.Tensor) -> torch.Tensor:
        """Drop in positive probability after removing each window and re-gating."""
        hidden, _ = self.similarities(self.parts(bag))
        count = int(hidden.shape[0])
        if count < 2:
            return torch.full((count,), float("nan"), device=hidden.device)
        logits, _, energy = self.attend(hidden)
        full = torch.softmax(logits, dim=0)[1]
        shifted = energy - energy.max()
        weight = torch.exp(shifted)
        total = weight.sum()
        denom = (total - weight).clamp_min(1e-12)
        mass = weight[:, None] * hidden
        held = (mass.sum(dim=0, keepdim=True) - mass) / denom[:, None]
        partial = torch.softmax(self.head(held), dim=1)[:, 1]
        return full - partial


class ProtoMILModel(RegionModel):
    """Train on ``Y_r``. Score a window by its share of ``η_1 - η_0``."""

    def __init__(
        self,
        seed: int = 0,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        epochs: int = 80,
        patience: int = 15,
        device: str = "auto",
    ) -> None:
        self.task_type = "binary"
        self.seed = seed
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.device_name = device
        self.classes_ = None

    def _seed_all(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _device(self) -> torch.device:
        if self.device_name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device_name)

    @staticmethod
    def _raw_bags(features: pd.DataFrame) -> list[np.ndarray]:
        if "bag" not in features.columns:
            raise ValueError("ProtoMILModel requires a 'bag' feature column")
        return [np.asarray(x, dtype=np.float32) for x in features["bag"]]

    def _fit_scaler(self, bags: list[np.ndarray]) -> None:
        nonempty = [x for x in bags if x.ndim == 2 and len(x)]
        if not nonempty:
            raise ValueError("All training regions have empty local-window bags")
        all_x = np.concatenate(nonempty, axis=0).astype(float)
        self._median = np.nanmedian(all_x, axis=0)
        self._median = np.nan_to_num(self._median, nan=0.0)
        filled = np.where(np.isnan(all_x), self._median[None, :], all_x)
        self._mean = filled.mean(axis=0)
        self._std = filled.std(axis=0)
        self._std[self._std < 1e-8] = 1.0
        self._input_dim = int(all_x.shape[1])

    def _bag_tensor(self, bag: np.ndarray) -> torch.Tensor:
        if bag.ndim != 2 or bag.shape[1] != self._input_dim:
            raise ValueError(f"Invalid bag shape {bag.shape}; expected (*, {self._input_dim})")
        if len(bag) == 0:
            bag = np.zeros((0, self._input_dim), dtype=np.float32)
        else:
            bag = np.where(np.isnan(bag), self._median[None, :], bag)
            bag = (bag - self._mean[None, :]) / self._std[None, :]
        return torch.as_tensor(np.ascontiguousarray(bag), dtype=torch.float32, device=self.device_)

    def _parts_by_class(self) -> dict[int, torch.Tensor]:
        pools: dict[int, list[torch.Tensor]] = {0: [], 1: []}
        was_training = self._net.training
        self._net.eval()
        with torch.no_grad():
            for tensor, label in zip(self._train_tensors, self._train_y):
                rows = self._net.parts(tensor).reshape(-1, PART_DIM)
                pools[int(label)].append(rows)
        if was_training:
            self._net.train()
        return {label: torch.cat(rows, dim=0) for label, rows in pools.items() if rows}

    def _init_prototypes(self) -> None:
        """Copy ``K_p`` training parts of each class into ``P^c`` before the first step."""
        pools = self._parts_by_class()
        rng = np.random.default_rng(self.seed)
        with torch.no_grad():
            for label in (0, 1):
                pool = pools[label]
                replace = int(pool.shape[0]) < N_PROTO
                pick = rng.choice(int(pool.shape[0]), size=N_PROTO, replace=replace)
                start = label * N_PROTO
                self._net.prototypes.data[start : start + N_PROTO] = pool[pick]

    def _project(self) -> None:
        """Replace each prototype by the nearest same-class training part."""
        pools = self._parts_by_class()
        with torch.no_grad():
            for label in (0, 1):
                pool = pools[label]
                start = label * N_PROTO
                block = self._net.prototypes.data[start : start + N_PROTO]
                nearest = (block[:, None, :] - pool[None, :, :]).square().sum(dim=-1).argmin(dim=1)
                self._net.prototypes.data[start : start + N_PROTO] = pool[nearest]

    def fit(self, features: pd.DataFrame, target):
        self._seed_all()
        features = features.loc[list(target.index)]
        labels = [int(v) for v in pd.Series(target).to_numpy()]
        paired = [
            (bag, label)
            for bag, label in zip(self._raw_bags(features), labels)
            if getattr(bag, "ndim", 0) == 2 and len(bag) > 0
        ]
        if {label for _, label in paired} != {0, 1}:
            raise ValueError("ProtoMIL training requires region labels 0 and 1")
        bags = [bag for bag, _ in paired]
        self._train_y = [label for _, label in paired]
        self._fit_scaler(bags)
        self.classes_ = np.asarray([0, 1])
        self.device_ = self._device()
        self._net = _ProtoMILNet(self._input_dim).to(self.device_)
        self._train_tensors = [self._bag_tensor(bag) for bag in bags]
        self._init_prototypes()
        optimizer = torch.optim.Adam(
            self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay,
        )
        best_loss, best_state, stale = float("inf"), None, 0
        for epoch in range(1, self.epochs + 1):
            self._net.train()
            optimizer.zero_grad()
            losses = [
                self._net.bag_loss(tensor, label)
                for tensor, label in zip(self._train_tensors, self._train_y)
            ]
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
            value = float(loss.detach().cpu())
            if value < best_loss - 1e-5:
                best_loss, stale = value, 0
                best_state = copy.deepcopy(self._net.state_dict())
            else:
                stale += 1
            if epoch % PROJECTION_INTERVAL == 0:
                self._project()
            if self.patience and stale >= self.patience:
                break
        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._project()
        self._net.eval()
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self._net.eval()
        rows = []
        with torch.no_grad():
            for bag in self._raw_bags(features):
                if len(bag) == 0:
                    rows.append(np.array([np.nan, np.nan], dtype=np.float64))
                    continue
                logits, _ = self._net.contribution(self._bag_tensor(bag))
                rows.append(torch.softmax(logits, dim=0).cpu().numpy().astype(np.float64))
        return np.asarray(rows)

    def window_scores(self, bag: np.ndarray) -> np.ndarray:
        """``s_i`` in window-row order."""
        self._net.eval()
        with torch.no_grad():
            if len(bag) == 0:
                return np.zeros(0, dtype=np.float64)
            scores, _ = self._net.contribution(self._bag_tensor(bag))
            return scores.detach().cpu().numpy().astype(np.float64, copy=False)

    # Prototype similarities
    def prototype_similarities(self, bag: np.ndarray, positive_only: bool = True) -> np.ndarray:
        """Per-window prototype similarities ``h_{i,k}`` in window-row order.

        Returns shape ``(n, N_PROTO)`` for the positive-class prototypes ``P^1``
        when ``positive_only`` is True, or ``(n, 2 * N_PROTO)`` for ``P^0 ∪ P^1``.
        """
        self._net.eval()
        width = self._net.n_proto if positive_only else 2 * self._net.n_proto
        with torch.no_grad():
            if len(bag) == 0:
                return np.zeros((0, width), dtype=np.float64)
            hidden, _ = self._net.similarities(self._net.parts(self._bag_tensor(bag)))
            if positive_only:
                hidden = hidden[:, self._net.n_proto :]
            return hidden.detach().cpu().numpy().astype(np.float64, copy=False)

    def leave_one_out_scores(self, bag: np.ndarray) -> np.ndarray:
        """``π(X) - π(X without i)``. Missing when the bag has fewer than two windows."""
        self._net.eval()
        with torch.no_grad():
            if len(bag) == 0:
                return np.zeros(0, dtype=np.float64)
            scores = self._net.leave_one_out(self._bag_tensor(bag))
            return scores.detach().cpu().numpy().astype(np.float64, copy=False)

    @classmethod
    def from_payload(cls, payload: dict) -> "ProtoMILModel":
        model = cls(
            seed=int(payload["seed"]),
            lr=float(payload["lr"]),
            weight_decay=float(payload["weight_decay"]),
            epochs=int(payload["epochs"]),
            patience=int(payload["patience"]),
            device="cpu",
        )
        model._median = np.asarray(payload["median"])
        model._mean = np.asarray(payload["mean"])
        model._std = np.asarray(payload["std"])
        model._input_dim = int(payload["input_dim"])
        model.classes_ = np.asarray(payload["classes"])
        model.device_ = torch.device("cpu")
        model._net = _ProtoMILNet(model._input_dim)
        model._net.load_state_dict(payload["state_dict"])
        model._net.eval()
        return model
