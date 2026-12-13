"""Unsupervised CytoCommunity on a single region.

A GCN embeds the phenotype matrix on the spatial graph. An MLP and softmax
assign every cell a distribution over K tissue cellular neighborhoods. The
only training loss is MinCut. There is no region label and no window label.
"""
from __future__ import annotations
import math

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class _GCN(nn.Module):
    """H^{l+1} = ReLU(D~^{-1/2} A~ D~^{-1/2} H^l W^l), H^0 = X.

    # TODO: A~ = A + I and D~ is the degree of A~, built here and not stored
    #       in the MinCut adjacency.
    # TODO: n_layers is unspecified. Keep it a constructor argument.
    # TODO: forward(X, A) -> Z with shape (N, d). W^l are these Linear weights.
    #       Z is the embedding, not W.
    """

    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0:
            raise ValueError("in_dim and hidden_dim must be positive.")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1.")

        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)

        dims = [self.in_dim] + [self.hidden_dim] * self.n_layers
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(self.n_layers)
        )

    def forward(
        self, features: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        # features is (N, F) or (B, N, F). Each graph adds its own self-loops.
        n_nodes = int(adjacency.shape[-1])
        if n_nodes == 0:
            return features.new_empty(features.shape[:-1] + (self.hidden_dim,))

        # A~ = A + I（不原地修改传入的 adjacency，避免污染外部 MinCut 用的 A）
        eye = torch.eye(n_nodes, device=adjacency.device, dtype=adjacency.dtype)
        a_tilde = adjacency + eye

        # D~^{-1/2} A~ D~^{-1/2}，用广播代替构造 N×N 对角矩阵，更省显存。
        # 有 batch 维时，每个图仍用自己的度，不和别的图混在一起。
        deg_tilde = a_tilde.sum(dim=-1).clamp(min=1e-12)
        inv_sqrt_deg = deg_tilde.pow(-0.5)
        norm_adj = inv_sqrt_deg.unsqueeze(-1) * a_tilde * inv_sqrt_deg.unsqueeze(-2)

        h = features
        for layer in self.layers:
            h = F.relu(norm_adj @ layer(h))
        return h


class _AssignmentMLP(nn.Module):
    """S = softmax(MLP(Z)), with S shaped (N, K).

    # TODO: MLP depth and width are unspecified. K is the preset upper bound
    #       on the number of TCNs, not a learned output size.
    """

    def __init__(
        self, 
        in_dim: int, 
        n_communities: int,
        hidden_dim: int |None = None,
        n_layers: int=2) -> None:
        super().__init__()
        if in_dim <= 0 or n_communities <= 0:
            raise ValueError("in_dim and n_communities must be positive.")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        self.in_dim = int(in_dim)
        self.n_communities = int(n_communities)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else self.in_dim
        layers: list[nn.Module]=[]
        if n_layers ==1:
            layers.append(nn.Linear(self.in_dim, self.n_communities))
        else:
            layers.append(nn.Linear(self.in_dim, self.hidden_dim))
            layers.append(nn.ReLU())
            # 插入隐藏层学习特征
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
                layers.append(nn.ReLU())
            # 最后一层输出用于社区打分
            layers.append(nn.Linear(self.hidden_dim, self.n_communities))
        self.net = nn.Sequential(*layers)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        logits = self.net(embedding)
        return F.softmax(logits, dim=-1)


def mincut_loss(
    assignment: torch.Tensor,
    adjacency: torch.Tensor,
    degree: torch.Tensor,
) -> torch.Tensor:
    """Cut term plus the orthogonality penalty.

    L = -Tr(S^T A S) / Tr(S^T D S)
        + || S^T S / ||S^T S||_F - I_K / sqrt(K) ||_F

    # TODO: A and D are the symmetrized kNN graph, without the GCN self-loops.
    # TODO: guard a zero denominator in the cut term.
    # TODO: K = assignment.shape[1]. The trace and Frobenius norm follow the spec.
    """
    n_nodes, n_communities = assignment.shape
    if n_nodes == 0:
        return assignment.new_tensor(0.0)

    eps = 1e-15

    # Cut term: -Tr(S^T A S) / Tr(S^T D S)
    # 先算 A @ S（形状 N x K），再左乘 S^T 得到 K x K，避免大矩阵乘法开销
    num = torch.trace(assignment.T @ (adjacency @ assignment))
    if degree.ndim == 1:
        den = torch.trace(assignment.T @ (degree.unsqueeze(1) * assignment))
    else:
        den = torch.trace(assignment.T @ (degree @ assignment))
    cut_loss = -num / den.clamp(min=eps)

    # Orthogonality term: || S^T S / ||S^T S||_F - I_K / sqrt(K) ||_F
    sts = assignment.T @ assignment
    # Frobenius norm of S^T S, clamp to avoid division by zero
    sts_norm = torch.norm(sts, p="fro").clamp(min=eps)
    eye = torch.eye(
        n_communities, device=assignment.device, dtype=assignment.dtype
    )
    ortho_loss = torch.norm(
        sts / sts_norm - eye / math.sqrt(n_communities), p="fro"
    )

    return cut_loss + ortho_loss


class CytoCommunityModel:
    """Fit one region. ``fit`` updates the GCN weights and the MLP weights."""

    def __init__(
        self,
        n_communities: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        lr: float = 1e-3,
        epochs: int = 200,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        self.n_communities = int(n_communities)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.seed = int(seed)
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)
        self._encoder: _GCN | None = None
        self._assignment: _AssignmentMLP | None = None

    def fit(
        self,
        features: np.ndarray,
        adjacency: np.ndarray,
        degree: np.ndarray,
    ) -> "CytoCommunityModel":
        """Minimize L_MinCut. There is no early-stopping label.

        # TODO: build **_GCN and _AssignmentMLP** from features.shape[1] and K.
        # TODO: each step is L_MinCut(S, A, D). Update W^l and the MLP parameters.
        # TODO: one region is one graph. Do not pool this graph with another region.
        """
        """Minimize L_MinCut. There is no early-stopping label."""
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        in_dim = int(features.shape[1])
        self._encoder = _GCN(
            in_dim=in_dim,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
        ).to(self.device)
        self._assignment = _AssignmentMLP(
            in_dim=self.hidden_dim,
            n_communities=self.n_communities,
        ).to(self.device)

        if features.shape[0] == 0:
            return self

        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(degree, dtype=torch.float32, device=self.device)

        optimizer = torch.optim.Adam(
            list(self._encoder.parameters())
            + list(self._assignment.parameters()),
            lr=self.lr,
        )

        self._encoder.train()
        self._assignment.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            embedding = self._encoder(x, a)
            assignment = self._assignment(embedding)
            loss = mincut_loss(assignment, a, d)
            loss.backward()
            optimizer.step()

        return self

    def soft_assignment(
        self,
        features: np.ndarray,
        adjacency: np.ndarray,
    ) -> np.ndarray:
        """Return S with shape (N, K). Dropout is off.

        # TODO: eval mode, no gradient.
        Output probablities
        """
        if self._encoder is None or self._assignment is None:
            raise RuntimeError("Call fit() before soft_assignment().")
        if features.shape[0] == 0:
            return np.empty((0, self.n_communities), dtype=np.float32)

        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)

        self._encoder.eval()
        self._assignment.eval()
        with torch.no_grad():
            embedding = self._encoder(x, a)
            assignment = self._assignment(embedding)

        return assignment.cpu().numpy()

    def hard_assignment(
        self,
        features: np.ndarray,
        adjacency: np.ndarray,
    ) -> np.ndarray:
        """y_i = argmax_j S_ij. Shape (N,), dtype int.

        # TODO: this is one run. Do not majority-vote inside this method.
        Output labels through
        """
        probs = self.soft_assignment(features, adjacency)
        if probs.shape[0] == 0:
            return np.empty((0,), dtype=int)
        return np.argmax(probs, axis=1).astype(int)


class _RegionHead(nn.Module):
    """p_r = sigmoid(ReLU(h_r W_r + b_r) w_r + b)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, 1)

    def logit(self, region_vector: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.fc1(region_vector))
        return self.fc2(hidden).squeeze(-1)


class SupervisedCytoCommunity:
    """One shared parameter set for every region in a training fold.

    The cell GCN, assignment MLP, coarsened GCN, and region head are the
    fourteen arrays in the supervised note. beta is fixed.
    """

    def __init__(
        self,
        n_communities: int,
        hidden_dim: int = 32,
        n_layers: int = 2,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        epochs: int = 200,
        beta: float = 0.9,
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        self.n_communities = int(n_communities)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.beta = float(beta)
        self.seed = int(seed)
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._encoder: _GCN | None = None
        self._assignment: _AssignmentMLP | None = None
        self._pooled: _GCN | None = None
        self._head: _RegionHead | None = None

    def _build(self, in_dim: int) -> None:
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self._encoder = _GCN(in_dim, self.hidden_dim, self.n_layers).to(self.device)
        self._assignment = _AssignmentMLP(
            in_dim=self.hidden_dim,
            n_communities=self.n_communities,
            hidden_dim=self.hidden_dim,
            n_layers=2,
        ).to(self.device)
        self._pooled = _GCN(self.hidden_dim, self.hidden_dim, n_layers=1).to(self.device)
        self._head = _RegionHead(self.hidden_dim).to(self.device)

    def _modules(self) -> list[nn.Module]:
        if self._encoder is None or self._assignment is None or self._pooled is None or self._head is None:
            raise RuntimeError("Call fit() before using the model.")
        return [self._encoder, self._assignment, self._pooled, self._head]

    def _region_loss(
        self,
        features: np.ndarray,
        adjacency: np.ndarray,
        degree: np.ndarray,
        label: float,
    ) -> torch.Tensor:
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(degree, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(label, dtype=torch.float32, device=self.device)
        embedding = self._encoder(x, a)
        assignment = self._assignment(embedding)
        pooled_features = assignment.T @ embedding
        pooled_adjacency = assignment.T @ (a @ assignment)
        pooled_rows = self._pooled(pooled_features, pooled_adjacency)
        region_vector = pooled_rows.mean(dim=0)
        logit = self._head.logit(region_vector)
        mincut = mincut_loss(assignment, a, d)
        classify = F.binary_cross_entropy_with_logits(logit, y)
        return self.beta * mincut + (1.0 - self.beta) * classify

    def fit(self, regions: list[dict]) -> "SupervisedCytoCommunity":
        """Minimize the mean of L over the regions, one Adam step per epoch.

        Each item has ``x``, ``xy``, ``y``, and ``knn``. Graphs are computed
        once on the CPU and moved to the device one region at a time.
        """
        from benchmark.features.cell_knn_graph import knn_adjacency

        usable = [
            region for region in regions
            if region["x"].shape[0] >= 2 and region["x"].shape[1] > 0 and float(region["y"]) in (0.0, 1.0)
        ]
        if not usable:
            raise ValueError("Supervised CytoCommunity needs at least one labeled region.")
        # Coordinates and k never change during training; rebuilding the
        # cKDTree and dense adjacency for every epoch wastes CPU time.
        graphs = []
        for region in usable:
            adjacency, degree = knn_adjacency(region["xy"], k=int(region["knn"]))
            # Keep the CPU cache compact: an N×N float32 graph is costly
            # when several GPU workers load the same dataset.
            graphs.append((
                region["x"], np.packbits(adjacency.astype(np.uint8), axis=1),
                adjacency.shape[1], np.diag(degree).copy(), float(region["y"]),
            ))
        self._build(int(usable[0]["x"].shape[1]))
        optimizer = torch.optim.Adam(
            [param for module in self._modules() for param in module.parameters()],
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        count = len(graphs)
        for module in self._modules():
            module.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            total = torch.zeros((), device=self.device)
            for features, packed, n_nodes, degree, label in graphs:
                adjacency = np.unpackbits(packed, axis=1, count=n_nodes).astype(np.float32)
                loss = self._region_loss(features, adjacency, degree, label) / count
                loss.backward()
                total += loss.detach()
            optimizer.step()
            if epoch == 0 or epoch + 1 == self.epochs or (epoch + 1) % 50 == 0:
                print(f"  epoch {epoch + 1}/{self.epochs} mean_L={total.item():.4f}", flush=True)
        return self

    def soft_assignment(self, features: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
        if self._encoder is None or self._assignment is None:
            raise RuntimeError("Call fit() before soft_assignment().")
        if features.shape[0] == 0:
            return np.empty((0, self.n_communities), dtype=np.float32)
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
        for module in self._modules():
            module.eval()
        with torch.no_grad():
            assignment = self._assignment(self._encoder(x, a))
        return assignment.cpu().numpy()

    def region_probability(
        self,
        features: np.ndarray,
        adjacency: np.ndarray,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Probability p_r of the region label.

        ``mask`` has one value per cell. It multiplies the cell features and
        stays in the graph so an explainer can update it. The adjacency is
        unchanged.

        # TODO: cell LOO does not use this mask. See
        #       benchmark.motifs.cytocommunity_loo. Dropping cell i deletes its
        #       row of X and its row and column of A, then rereads p_r.
        """
        if self._encoder is None:
            raise RuntimeError("Call fit() before region_probability().")
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(adjacency, dtype=torch.float32, device=self.device)
        if mask is not None:
            cell_mask = mask.reshape(-1).to(device=self.device, dtype=torch.float32)
            x = x * cell_mask.unsqueeze(1)
        return self.region_probability_from_tensors(x, a)

    def region_probability_from_tensors(
        self,
        features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """p_r for one graph ``(N, F)`` or a batch of graphs ``(B, N, F)``.

        Tensors are already on ``self.device``. A batch item is normalized on
        its own adjacency, the same way as a single graph.
        """
        if self._encoder is None or self._assignment is None or self._pooled is None or self._head is None:
            raise RuntimeError("Call fit() before region_probability().")
        embedding = self._encoder(features, adjacency)
        assignment = self._assignment(embedding)
        pooled_features = assignment.transpose(-1, -2) @ embedding
        pooled_adjacency = assignment.transpose(-1, -2) @ (adjacency @ assignment)
        pooled_rows = self._pooled(pooled_features, pooled_adjacency)
        reduce_dim = 0 if features.ndim == 2 else -2
        logit = self._head.logit(pooled_rows.mean(dim=reduce_dim))
        return torch.sigmoid(logit)

    def state_dict(self) -> dict:
        return {
            "n_communities": self.n_communities,
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "beta": self.beta,
            "in_dim": None if self._encoder is None else self._encoder.in_dim,
            "encoder": None if self._encoder is None else self._encoder.state_dict(),
            "assignment": None if self._assignment is None else self._assignment.state_dict(),
            "pooled": None if self._pooled is None else self._pooled.state_dict(),
            "head": None if self._head is None else self._head.state_dict(),
        }

    def load_state_dict(self, payload: dict) -> "SupervisedCytoCommunity":
        self._build(int(payload["in_dim"]))
        self._encoder.load_state_dict(payload["encoder"])
        self._assignment.load_state_dict(payload["assignment"])
        self._pooled.load_state_dict(payload["pooled"])
        self._head.load_state_dict(payload["head"])
        return self
