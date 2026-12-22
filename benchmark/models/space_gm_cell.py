"""Cell-level SPACE-GM. One 3-hop subgraph is one training sample.

This is the official readout, not ``benchmark.models.space_gm.SpaceGMClassifier``
(one graph per region, mean pool, cross-entropy).

For center cell ``i`` with subgraph nodes ``V_i``:

.. math::

    e_k &= \\mathrm{Embedding}(c_{k,0}) + \\mathrm{Linear}(c_{k,1:}) \\\\
    z_k &= \\mathrm{GNN}_{last}(C_i, A_i)_k \\\\
    h_i &= \\tfrac{1}{|V_i|}\\sum_{k \\in V_i} z_k \\\\
    \\ell_i &= \\mathrm{MLP}(h_i) \\\\
    L &= \\mathrm{BCEWithLogits}(\\ell_i, y)

``y`` is the region label copied onto every subgraph of that region.
The sigmoid is not applied before this loss. ``h_i`` is the mean of the
last-layer vectors in the subgraph, not the center cell's vector.

The region score is used only at evaluation:

.. math::

    \\ell_{bag} = \\tfrac{1}{N}\\sum_i \\ell_i, \\qquad p_{bag} = \\sigma(\\ell_{bag})

The update is ``θ_GNN`` together with the parameters of ``MLP``.
``p3`` has no ``torch_geometric``. A local GIN is enough; the ``space_gm``
environment already has ``spacegm.models.GNN_pred``.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

class _GINConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        pooled = torch.zeros_like(x)
        if edge_index.numel():
            source, target = edge_index
            pooled.index_add_(0, target, x[source])
        return self.mlp((1.0 + self.eps) * x + pooled)

class SpaceGMCellModel(nn.Module):
    """GIN on one subgraph, mean of the last-layer node vectors, then an MLP logit."""

    def __init__(self, n_types: int, n_extra: int, emb_dim: int = 512, n_layers: int = 3) -> None:
        super().__init__()
        self.n_types = int(n_types)
        self.n_extra = int(n_extra)
        self.emb_dim = int(emb_dim)
        self.n_layers = int(n_layers)
        # TODO: Embedding over the type id, plus Linear on the columns FeatureMask zeros.
        # TODO: n_layers GIN steps. The vector used below is the last layer only.
        # TODO: MLP maps the pooled vector to one logit. No sigmoid inside the MLP.
        self.epochs = 50
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 细胞类型查找表
        self.type_embedding = nn.Embedding(self.n_types, self.emb_dim)
        # 映射成一样长的向量
        self.extra_linear = nn.Linear(self.n_extra, self.emb_dim) if self.n_extra else None
        self.convs = nn.ModuleList()
        width = self.emb_dim
        for _ in range(self.n_layers):
            self.convs.append(_GINConv(width, self.emb_dim))
            width = self.emb_dim
        self.mlp = nn.Sequential(nn.Linear(self.emb_dim, self.emb_dim), nn.ReLU(), nn.Linear(self.emb_dim, 1))
        self.to(self.device)

    def embed(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Type-id embedding plus the linear map of the other columns.

        # TODO: features[:, 0] is the integer type id. features[:, 1:] feeds Linear.
        # TODO: after FeatureMask the Linear input is 0, so that term is the bias.
        # TODO: when ``mask`` is set, multiply the summed embedding of cell k by m_k.
        #       Do not multiply the raw type id.
        """
        type_id = features[:, 0].long().clamp(0, self.n_types - 1)
        embedded = self.type_embedding(type_id)
        if self.extra_linear is not None:
            extra = features[:, 1:] if features.shape[1] > 1 else features.new_zeros(features.shape[0], self.n_extra)
            embedded = embedded + self.extra_linear(extra)
        # 除掉目标cell
        if mask is not None:
            embedded = embedded * mask.reshape(-1, 1).to(embedded.dtype)
        return embedded

    def subgraph_embedding(self, features: torch.Tensor, edge_index: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Mean-pooled last-layer GNN embedding ``h_i`` for one subgraph."""
        if features.shape[0] == 0:
            raise ValueError("An empty subgraph is not a training sample.")
        hidden = self.embed(features, mask)
        for conv in self.convs:
            hidden = torch.relu(conv(hidden, edge_index))
        return hidden.mean(dim=0)

    def subgraph_logit(self, features: torch.Tensor, edge_index: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """One logit for one subgraph.

        # TODO: embed, then n_layers of GIN. z_k is the last-layer vector of node k.
        # TODO: h is the mean of z_k over the nodes in this subgraph, not the center row.
        # TODO: return MLP(h) as a logit. An empty subgraph is not a training sample.
        """
        return self.mlp(self.subgraph_embedding(features, edge_index, mask)).reshape(())

    def fit(self, subgraphs: list[dict], y: np.ndarray) -> "SpaceGMCellModel":
        """One BCEWithLogits term per subgraph. ``y[s]`` is the region label of subgraph ``s``.

        # TODO: each step updates θ_GNN and the MLP. Do not average probabilities
        #       inside the loss, and do not apply sigmoid before BCEWithLogits.
        # TODO: subgraphs from the same region share one y and do not share φ.
        """
        labels = np.asarray(y, dtype=np.float32)
        usable = [(graph, float(label)) for graph, label in zip(subgraphs, labels) if graph["C"].shape[0] > 0 and label in (0.0, 1.0)]
        if not usable:
            raise ValueError("SpaceGMCellModel needs at least one labeled subgraph.")
        self._fit_batches(usable, batch_size=16)
        return self

    def fit_regions(
        self,
        graphs: list[dict],
        labels: np.ndarray,
        batch_size: int = 16,
    ) -> "SpaceGMCellModel":
        """Train on each region's 3-hop subgraphs. One region is built at a time.

        Each subgraph uses that region's ``Y_r``. A step is the mean
        ``BCEWithLogits`` of one batch, and it updates the GNN and the MLP.
        """
        from benchmark.features.space_gm_cell_graph import three_hop_subgraph

        pairs = []
        for graph, label in zip(graphs, np.asarray(labels, dtype=np.float32)):
            y_value = float(label)
            if y_value in (0.0, 1.0) and int(graph["x"].shape[0]) > 0:
                pairs.append((graph, y_value))
        if not pairs:
            raise ValueError("SpaceGMCellModel needs at least one labeled region.")
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        self.train()
        if all("neighborhood_cache" in graph for graph, _ in pairs):
            from benchmark.features.space_gm_cell_graph import materialize_three_hop_subgraphs

            prepared = []
            for graph, label in pairs:
                subgraphs = graph.get("_prepared_subgraphs")
                if subgraphs is None:
                    subgraphs = materialize_three_hop_subgraphs(graph, graph["neighborhood_cache"])
                    graph["_prepared_subgraphs"] = subgraphs
                usable = [(subgraph, label) for subgraph in subgraphs if subgraph["C"].shape[0] > 0]
                prepared.append(usable)
            for _epoch in range(self.epochs):
                for usable in prepared:
                    self._fit_batches(usable, batch_size=batch_size, optimizer=optimizer)
            return self
        for _epoch in range(self.epochs):
            for graph, label in pairs:
                n_cells = int(graph["x"].shape[0])
                usable = []
                for center in range(n_cells):
                    subgraph = three_hop_subgraph(graph, center)
                    if subgraph["C"].shape[0] > 0:
                        usable.append((subgraph, label))
                self._fit_batches(usable, batch_size=batch_size, optimizer=optimizer)
        return self

    def _fit_batches(
        self,
        usable: list[tuple[dict, float]],
        batch_size: int,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        if optimizer is None:
            optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
            epochs = self.epochs
        else:
            epochs = 1
        self.train()
        for _epoch in range(epochs):
            for start in range(0, len(usable), batch_size):
                batch = usable[start:start + batch_size]
                if not batch:
                    continue
                optimizer.zero_grad()
                logits = self._batch_subgraph_logits([graph for graph, _ in batch])
                targets = torch.tensor(
                    [label for _, label in batch],
                    dtype=torch.float32,
                    device=self.device,
                )
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
                loss.backward()
                optimizer.step()

    def _batch_subgraph_logits(
        self,
        graphs: list[dict],
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run independent subgraphs together using a block-diagonal adjacency."""
        feature_parts = []
        edge_parts = []
        graph_id_parts = []
        mask_parts = []
        node_offset = 0
        for graph_id, graph in enumerate(graphs):
            features = torch.as_tensor(graph["C"], dtype=torch.float32, device=self.device)
            edges = torch.as_tensor(graph["edge_index"], dtype=torch.int64, device=self.device)
            feature_parts.append(features)
            if edges.numel():
                edge_parts.append(edges + node_offset)
            graph_id_parts.append(torch.full(
                (features.shape[0],),
                graph_id,
                dtype=torch.int64,
                device=self.device,
            ))
            if mask is not None:
                global_index = torch.as_tensor(
                    graph["global_index"], dtype=torch.int64, device=mask.device,
                )
                mask_parts.append(mask[global_index])
            node_offset += int(features.shape[0])

        features = torch.cat(feature_parts, dim=0)
        edge_index = torch.cat(edge_parts, dim=1) if edge_parts else torch.empty(
            (2, 0), dtype=torch.int64, device=self.device,
        )
        graph_ids = torch.cat(graph_id_parts, dim=0)
        node_mask = torch.cat(mask_parts, dim=0) if mask_parts else None
        hidden = self.embed(features, node_mask)
        for conv in self.convs:
            hidden = torch.relu(conv(hidden, edge_index))
        pooled = torch.zeros(
            (len(graphs), hidden.shape[1]),
            dtype=hidden.dtype,
            device=self.device,
        )
        pooled.index_add_(0, graph_ids, hidden)
        counts = torch.bincount(graph_ids, minlength=len(graphs)).to(hidden.dtype)
        pooled = pooled / counts.reshape(-1, 1)
        return self.mlp(pooled).reshape(-1)

    def region_probability(self, subgraphs: list[dict], mask: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluation score of one region. Detach this before the explainer loss.

        # TODO: ell_bag is the mean of the subgraph logits. p_bag = sigmoid(ell_bag).
        # TODO: ``mask`` is one scalar per cell of the region. Cell k uses the same
        #       m_k in every subgraph that contains it. None means an unmasked forward.
        """
        self.eval()
        usable = [graph for graph in subgraphs if graph["C"].shape[0] > 0]
        track = mask is not None and mask.requires_grad and torch.is_grad_enabled()
        context = torch.enable_grad() if track else torch.no_grad()
        with context:
            logits = [
                self._batch_subgraph_logits(usable[start:start + 64], mask=mask)
                for start in range(0, len(usable), 64)
            ]
        if not usable:
            return torch.tensor(float("nan"), device=self.device)
        return torch.sigmoid(torch.cat(logits).mean())
