"""Grad-CAM on the window CNN, plus the bag-probability drop.

The full-window score is the Grad-CAM map at the last convolutional layer.
Leave-one-out is not a Grad-CAM quantity: it is ``p_bag - p_bag`` after that
window's input is set to the zero vector. Guided Grad-CAM is not used.
"""
from __future__ import annotations

import numpy as np
import torch

from benchmark.models.window_cnn import WindowCNNModel


def _forward(model: WindowCNNModel, image: np.ndarray, mask: np.ndarray):
    image_t = torch.tensor(np.asarray(image, dtype=np.float32), device=model.device)
    mask_t = torch.tensor(np.asarray(mask, dtype=bool), device=model.device)
    return image_t, mask_t


def gradcam_map(model: WindowCNNModel, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``L_w = ReLU(sum_k alpha_k A_w^k)`` on the window grid.

    ``alpha_k`` averages ``dz_bag / dA_w^k`` over the ``K`` windows. Empty
    cells stay NaN. The backward pass starts at ``z_bag`` with upstream
    gradient 1, before the sigmoid.
    """
    if model._net is None:
        raise RuntimeError("Model is not fitted yet.")
    model._net.eval()
    image_t, mask_t = _forward(model, image, mask)
    if int(mask_t.sum()) == 0:
        return np.full(mask_t.shape, np.nan, dtype=np.float64)
    activation, logit = model.activation_and_logit(image_t, mask_t)
    activation.retain_grad()
    model._net.zero_grad(set_to_none=True)
    logit.backward(torch.ones_like(logit))
    gradient = activation.grad
    valid = mask_t
    alpha = gradient[:, valid].mean(dim=1)
    weighted = (alpha[:, None, None] * activation.detach()).sum(dim=0)
    heat = torch.relu(weighted).detach().cpu().numpy().astype(np.float64, copy=False)
    heat = heat.copy()
    heat[~valid.detach().cpu().numpy()] = np.nan
    return heat


def leave_one_out_map(model: WindowCNNModel, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``p_bag - p_bag,-w`` with window ``w``'s channels replaced by zeros.

    The grid size stays the same. Empty cells stay NaN. One window still has
    a defined drop.
    """
    if model._net is None:
        raise RuntimeError("Model is not fitted yet.")
    model._net.eval()
    image_t, mask_t = _forward(model, image, mask)
    drops = np.full(tuple(mask_t.shape), np.nan, dtype=np.float64)
    if int(mask_t.sum()) == 0:
        return drops
    with torch.no_grad():
        base = torch.sigmoid(model.activation_and_logit(image_t, mask_t)[1])
        rows, cols = torch.where(mask_t)
        for row, col in zip(rows.tolist(), cols.tolist()):
            knocked = image_t.clone()
            knocked[:, row, col] = 0
            held = torch.sigmoid(model.activation_and_logit(knocked, mask_t)[1])
            drops[row, col] = float((base - held).detach().cpu())
    return drops


def window_scores(
    model: WindowCNNModel,
    features: np.ndarray,
    cx_um: np.ndarray,
    cy_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM and leave-one-out scores in the same order as ``features``."""
    image, mask, flat = model.layout(features, cx_um, cy_um)
    count = int(len(flat))
    if count == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    heat = gradcam_map(model, image, mask).reshape(-1)
    drop = leave_one_out_map(model, image, mask).reshape(-1)
    return heat[flat], drop[flat]
