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