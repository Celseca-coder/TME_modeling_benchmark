"""Per-region window mask on a frozen window GNN.

Stage 2. ``ω``, ``w``, and ``b`` stay frozen. Each window has its own scalar
``φ_j``, and nothing is shared across regions.

.. math::

    m_j &= \\sigma(\\phi_j) \\\\
    x'_j &= m_j x_j \\\\
    h'_j &= \\mathrm{GNN}(x'_j, A) \\\\
    p'_j &= \\sigma(w^\\top h'_j + b) \\\\
    p'_{bag} &= \\tfrac{1}{K}\\sum_{j=1}^{K} p'_j \\\\
    L' &= \\mathrm{BCE}(p'_{bag}, p_{bag}) + \\lambda \\sum_j m_j

``p_bag`` is the stage-1 probability detached from the graph. The sum is over
the recomputed ``p'_j``, not over ``m_j p_j``. The window score is ``φ_j``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from benchmark.models.window_gnn import WindowGNNModel


def explain_windows(
    model: WindowGNNModel,
    x: np.ndarray,
    edge_index: np.ndarray,
    lam: float = 1e-2,
    steps: int = 200,
    lr: float = 1e-1,
    seed: int = 0,
) -> np.ndarray:
    """Return ``φ`` of shape ``(K,)`` for one region.

    # TODO: compute p_bag with model.predict_windows and detach it.
    # TODO: φ_j is a parameter, initialized near 0 so m_j starts near 1/2.
    # TODO: each step calls model.masked_forward. Loss is
    #       BCE(p'_bag, p_bag) + lam * sum(m_j). Optimize φ only.
    # TODO: assert ω, w, and b receive no gradient.
    # TODO: K == 0 returns shape (0,). K == 1 is a normal one-node graph.
    # TODO: return φ, not m. Higher φ means the window is kept.
    """
    # K是节点数量
    K = len(x)
    # TODO: K == 0 returns shape (0,). 
    if K == 0:
        return np.empty((0,), dtype=np.float32)

    torch.manual_seed(seed)
    device = model.device
    # 只反传一个数，脱离计算图
    p_bag_float, _ = model.predict_windows(x, edge_index)
    target_p_bag = torch.tensor(p_bag_float, dtype=torch.float32, device=device)

    # Freeze all GNN parameters (ω, w, b)
    if model._net is not None:
        for param in model._net.parameters():
            param.requires_grad = False
            param.grad = None
    # 用一个极小的随机数初始化，既能保持在 0 附近 (sigmoid(0) = 0.5)，又能打破梯度对称性
    phi = torch.randn(K, dtype=torch.float32, device=device) * 0.01
    phi.requires_grad_(True)

    # Optimize phi only.
    optimizer = torch.optim.Adam([phi], lr=lr)
    for step in range(steps):
        optimizer.zero_grad()

        # m_j = σ(φ_j)
        m = torch.sigmoid(phi)

        # masked_forward 内部会自动处理 x'_j = m_j * x_j
        p_prime_bag, _ = model.masked_forward(x, edge_index, m)

        # Loss = BCE(p'_bag, p_bag) + λ * sum(m_j)
        # PyTorch 的 binary_cross_entropy 允许 target 也是概率值 (0~1之间)
        loss_bce = F.binary_cross_entropy(p_prime_bag, target_p_bag)
        loss_reg = lam * m.sum()
        loss = loss_bce + loss_reg

        loss.backward()

        # omega, w, and b receive no gradient.
        if model._net is not None:
            for param in model._net.parameters():
                assert param.grad is None, "Frozen GNN parameters received gradients!"

        optimizer.step()

    # 返回最终优化好的 φ_j
    return phi.detach().cpu().numpy()

# 只有这个文件中的leave_one_out_windows中使用了该函数
def _nodes_within_hops(edge_index: np.ndarray, n_nodes: int, hops: int) -> list[np.ndarray]:
    """Closed neighborhood of each node. Edges are treated as undirected."""
    neighbors: list[set[int]] = [set() for _ in range(n_nodes)]
    if edge_index.size:
        for source, target in np.asarray(edge_index, dtype=int).T:
            if source == target:
                continue
            neighbors[int(source)].add(int(target))
            neighbors[int(target)].add(int(source))
    reachable: list[np.ndarray] = []
    for start in range(n_nodes):
        seen = {start}
        frontier = [start]
        for _ in range(hops):
            nxt: list[int] = []
            for node in frontier:
                for other in neighbors[node]:
                    if other not in seen:
                        seen.add(other)
                        nxt.append(other)
            frontier = nxt
        reachable.append(np.fromiter(seen, dtype=int))
    return reachable

def leave_one_out_windows(
    model: WindowGNNModel,
    x: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    """Return ``s_j^LOO = p_bag - p_bag,-j`` of shape ``(K,)``."""
    if model._net is None:
        raise RuntimeError("Model is not fitted yet.")
    count = int(len(x))
    if count == 0:
        return np.zeros(0, dtype=np.float64)
    model._net.eval()
    scaled = np.where(np.isnan(x), model._median, x)
    scaled = (scaled - model._mean) / model._std
    hops = int(model.n_layers)
    neighborhoods = _nodes_within_hops(edge_index, count, hops)
    edge_t = torch.tensor(edge_index, dtype=torch.int64, device=model.device)
    base_t = torch.tensor(scaled, dtype=torch.float32, device=model.device)
    with torch.no_grad():
        # 整个region的概率和窗口的概率
        p_bag_t, p_j_t = model._net(base_t, edge_t, mask=None)
        cached = p_j_t.detach()
        p_bag = float(p_bag_t.detach().cpu())
    drops = np.empty(count, dtype=np.float64)
    for window in range(count):
        touched = neighborhoods[window]
        knocked = base_t.clone()
        knocked[window] = 0
        with torch.no_grad():
            _bag, replaced = model._net(knocked, edge_t, mask=None)
        mixed = cached.clone()
        mixed[touched] = replaced[touched]
        p_without = p_bag + float((mixed[touched] - cached[touched]).sum().cpu()) / count
        drops[window] = p_bag - p_without
    return drops