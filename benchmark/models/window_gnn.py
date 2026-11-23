"""Window-level GNN trained as mean-pooled MIL.

Stage 1 of SPACE-GM + GNN explainer. Nodes are windows, not cells. This is
not ``benchmark.models.space_gm.SpaceGMClassifier``: that model pools cell
embeddings and then classifies the graph. Here each window is classified
first and the bag probability is the mean of those probabilities.

.. math::

    h_j &= \\mathrm{GNN}(x_j, A) \\\\
    p_j &= \\sigma(w^\\top h_j + b) \\\\
    p_{bag} &= \\tfrac{1}{K}\\sum_j p_j \\\\
    L &= \\mathrm{BCE}(p_{bag}, Y_r)

``ω`` is the GNN parameter set. The update is ``ω`` together with the linear
head ``(w, b)``. Training uses the region label only. The explainer lives in
``benchmark.motifs.gnn_explainer`` and must see a frozen forward that accepts
a per-window feature mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _GINConv(nn.Module):
    """GIN step ``MLP((1 + ε) x_i + Σ_{j neighbor of i} x_j)``.

    Same update as ``torch_geometric.nn.GINConv``. The training environment
    does not have that package, so the sum stays in PyTorch.
    """

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        aggregated = torch.zeros_like(x)
        if edge_index.numel():
            source, target = edge_index
            aggregated.index_add_(0, target, x[source])
        return self.mlp((1.0 + self.eps) * x + aggregated)


def _early_stop_indices(df_train: pd.DataFrame, y_valid: np.ndarray, seed: int):
    """Hold out 20% for early stopping. Patients stay intact when ``patient_id`` is present."""
    indices = np.arange(len(y_valid))
    if "patient_id" in df_train.columns:
        patients = df_train["patient_id"].astype(str).to_numpy()
        uniq = pd.unique(patients)
        if len(uniq) >= 2:
            mode = (
                pd.DataFrame({"patient_id": patients, "y": y_valid})
                .groupby("patient_id", sort=False)["y"]
                .agg(lambda values: float(pd.Series(values).mode().iloc[0]))
            )
            stratify = mode.to_numpy() if mode.nunique() > 1 else None
            try:
                train_patients, val_patients = train_test_split(
                    mode.index.to_numpy(), test_size=0.2, random_state=seed, stratify=stratify,
                )
            except ValueError:
                train_patients, val_patients = train_test_split(
                    mode.index.to_numpy(), test_size=0.2, random_state=seed,
                )
            train_set = set(map(str, train_patients))
            val_set = set(map(str, val_patients))
            train_idx = [i for i, patient in enumerate(patients) if patient in train_set]
            val_idx = [i for i, patient in enumerate(patients) if patient in val_set]
            if train_idx and val_idx:
                return train_idx, val_idx
    try:
        return train_test_split(indices, test_size=0.2, random_state=seed, stratify=y_valid)
    except ValueError:
        return train_test_split(indices, test_size=0.2, random_state=seed)


def _resolve_device(device: str) -> torch.device:
    """CUDA when it is available. ``cpu`` stays on CPU. Graph construction does not come here."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _WindowGNN(nn.Module):
    """GNN encoder plus a linear window head.

    # TODO: choose the convolution (GIN matches the cell-level SPACE-GM encoder
    #       in benchmark/models/space_gm.py). Message passing uses the edge index
    #       from benchmark.features.window_graph.window_edge_index.
    # TODO: forward(x, edge_index, mask=None) -> (p_bag, p_j).
    #       mask is None during stage-1 training.
    #       When mask is set, use x' = mask * x and run the same GNN and head.
    #       Do not multiply the mask onto p_j.
    """

    def __init__(self, input_dim: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        # Build GIN convolution layers
        self.convs = nn.ModuleList()
        for i in range(n_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            # GIN expects an MLP for its inner aggregation step
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(_GINConv(mlp))
            
        # Linear head w, b
        # w^T*hidden_dim+b*1
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if(mask is not None):
            if(mask.dim()==1):
                # 维度对齐防止报错
                mask=mask.unsqueeze(1)
            x=x*mask
        # GNN forward
        h=x
        # 按照SPACE-GM的定义生成h
        for conv in self.convs:
            h = conv(h, edge_index)
            h = torch.relu(h)

        # Apply head: shape (K, 1) -> (K,)
        logits = self.head(h).squeeze(-1)
        
        # Do not multiply the mask onto p_j
        p_j = torch.sigmoid(logits)
        
        # 第一阶段p_bag生成
        p_bag = p_j.mean()
        
        return p_bag, p_j


class WindowGNNModel:
    """Patient-fold training is done by the caller. ``fit`` sees training regions.

    Window features are median-imputed and standardized on the training
    windows, matching the other MIL models. ``predict_bag`` returns ``p_bag``
    and ``p_j`` with the scaler applied and dropout off.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        epochs: int = 80,
        patience: int = 15,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = _resolve_device(device)
        self._net: _WindowGNN | None = None
        self._median: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._input_dim: int | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, bags: pd.DataFrame, y_r: pd.Series) -> "WindowGNNModel":
        """Train on region rows.

        ``bags`` has a ``bag`` column of ``(K, D)`` feature arrays and an
        ``edge_index`` column of ``(2, E)`` arrays. ``y_r`` is 0/1 and aligned
        to ``bags.index``.

        # TODO: fit the scaler on training windows whose region label is 0 or 1.
        # TODO: loss is BCE(p_bag, Y_r). Update ω, w, and b.
        # TODO: early-stop on a patient-level slice of these training regions.
        #       The outer split stays the caller's patient 5-fold.
        """
        """Train on region rows."""
        # 1. Filter valid labels for binary classification (0 or 1)
        valid_mask = y_r.isin([0, 1])
        df_train = bags.loc[valid_mask]
        y_valid = y_r.loc[valid_mask].astype(float).values
        
        X_list = df_train['bag'].tolist()
        E_list = df_train['edge_index'].tolist()

        # 2. Fit the scaler on all valid training windows
        all_windows = np.concatenate(X_list, axis=0)
        self._input_dim = all_windows.shape[1]
        self.classes_ = np.array([0, 1])

        # Calculate median, mean, and std (handling NaNs via median imputation)
        self._median = np.nanmedian(all_windows, axis=0)
        imputed_windows = np.where(np.isnan(all_windows), self._median, all_windows)
        
        self._mean = np.mean(imputed_windows, axis=0)
        self._std = np.std(imputed_windows, axis=0)
        self._std[self._std == 0] = 1.0  # Prevent division by zero

        # Helper to preprocess single arrays
        def _preprocess(x: np.ndarray) -> torch.Tensor:
            x_prep = np.where(np.isnan(x), self._median, x)
            x_prep = (x_prep - self._mean) / self._std
            return torch.tensor(x_prep, dtype=torch.float32, device=self.device)

        # 3. Create Early Stopping internal split (80-20)
        # TODO: early-stop on a patient-level slice of these training regions.
        #       The outer split stays the caller's patient 5-fold.
        train_idx, val_idx = _early_stop_indices(df_train, y_valid, self.seed)

        # Convert to tensor lists
        train_data = [
            (
                _preprocess(X_list[i]), 
                torch.tensor(E_list[i], dtype=torch.int64, device=self.device), 
                torch.tensor(y_valid[i], dtype=torch.float32, device=self.device)
            ) for i in train_idx
        ]
        val_data = [
            (
                _preprocess(X_list[i]), 
                torch.tensor(E_list[i], dtype=torch.int64, device=self.device), 
                torch.tensor(y_valid[i], dtype=torch.float32, device=self.device)
            ) for i in val_idx
        ]

        # 4. Initialize model and optimizer
        torch.manual_seed(self.seed)
        self._net = _WindowGNN(self._input_dim, self.hidden_dim, self.n_layers).to(self.device)
        
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.BCELoss()

        # 5. Training loop with early stopping
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_state = None

        for epoch in range(self.epochs):
            self._net.train()
            # Shuffle at each epoch
            np.random.shuffle(train_data)
            
            for x, edge_index, y in train_data:
                optimizer.zero_grad()
                p_bag, _ = self._net(x, edge_index)
                loss = criterion(p_bag, y)
                loss.backward()
                optimizer.step()

            # Validation
            self._net.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, edge_index, y in val_data:
                    p_bag, _ = self._net(x, edge_index)
                    loss = criterion(p_bag, y)
                    val_loss += loss.item()
            
            val_loss /= max(1, len(val_data))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_state = {k: v.cpu() for k, v in self._net.state_dict().items()}
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                break

        if best_state is not None:
            self._net.load_state_dict(best_state)
            self._net.to(self.device)

        return self

    def predict_windows(self, x: np.ndarray, edge_index: np.ndarray) -> tuple[float, np.ndarray]:
        """Frozen forward. Returns ``(p_bag, p_j)`` with ``p_j`` shaped ``(K,)``.

        # TODO: apply the training scaler, eval mode, no grad.
        """
        if self._net is None:
            raise RuntimeError("Model is not fitted yet.")
        self._net.eval()
        if len(x) == 0:
            return float("nan"), np.zeros(0, dtype=np.float64)
        x_prep = np.where(np.isnan(x), self._median, x)
        x_prep = (x_prep - self._mean) / self._std
        x_t = torch.tensor(x_prep, dtype=torch.float32, device=self.device)
        edge_t = torch.tensor(edge_index, dtype=torch.int64, device=self.device)
        with torch.no_grad():
            p_bag, p_j = self._net(x_t, edge_t, mask=None)
        return float(p_bag.detach().cpu()), p_j.detach().cpu().numpy().astype(np.float64, copy=False)

    @classmethod
    def from_payload(cls, payload: dict) -> "WindowGNNModel":
        """Rebuild a stage-1 model from ``window_gnn_payload``. ``φ`` is not in the file."""
        model = cls(
            hidden_dim=int(payload["hidden_dim"]),
            n_layers=int(payload["n_layers"]),
            lr=float(payload["lr"]),
            weight_decay=float(payload["weight_decay"]),
            seed=int(payload["seed"]),
        )
        model._input_dim = int(payload["input_dim"])
        model._median = np.asarray(payload["median"], dtype=float)
        model._mean = np.asarray(payload["mean"], dtype=float)
        model._std = np.asarray(payload["std"], dtype=float)
        model.classes_ = np.asarray(payload["classes"])
        model._net = _WindowGNN(model._input_dim, model.hidden_dim, model.n_layers).to(model.device)
        model._net.load_state_dict(payload["state_dict"])
        model._net.eval()
        return model

    def masked_forward(
        self,
        x: np.ndarray,
        edge_index: np.ndarray,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage-2 forward. ``mask`` is ``(K,)`` or ``(K, 1)`` and multiplies ``x``.

        Gradients must reach ``mask`` and stop at ω, w, and b.

        # TODO: scale x the same way as predict_windows, then call ``_net``
        #       with the mask. Do not detach the mask.
        """
        """Stage-2 forward. ``mask`` is ``(K,)`` or ``(K, 1)`` and multiplies ``x``."""
        if self._net is None:
            raise RuntimeError("Model is not fitted yet.")

        # Put model in eval mode (handles dropout/batchnorm correctly if they existed)
        self._net.eval()
        
        # Scale identically to predict_windows
        x_prep = np.where(np.isnan(x), self._median, x)
        x_prep = (x_prep - self._mean) / self._std
        
        x_t = torch.tensor(x_prep, dtype=torch.float32, device=self.device)
        edge_t = torch.tensor(edge_index, dtype=torch.int64, device=self.device)
        mask = mask.to(self.device)

        # Do NOT detach mask, do NOT use torch.no_grad(), because the Explainer
        # needs gradients to flow backward through omega/w/b into the mask.
        p_bag, p_j = self._net(x_t, edge_t, mask=mask)
        
        return p_bag, p_j
