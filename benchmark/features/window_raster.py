"""Single-cell window rasterization into simulated RGB images for EVA and DINOv2.

Each non-empty 100 µm x 100 µm square window ``[u_0, u_0 + 100) x [v_0, v_0 + 100)``
(50 µm step, from ``benchmark.features.window_grid.iter_windows``) is rendered
onto a 224 x 224 RGB canvas.

.. math::

    (p_i, q_i) = \\left(\\frac{u_i - u_0}{100}\\cdot 224,\\;
                        \\frac{v_i - v_0}{100}\\cdot 224\\right)

Each cell is drawn as a filled disk of fixed pixel radius ``r_px`` on a uniform
background using a fixed, shared per-cell-type RGB color ``c(t) in [0, 1]^3``
(or optionally 3-channel RGB from training-set PCA on biomarker expression),
then channel-normalized.

``rasterize_region_windows`` accepts ``mean`` and ``std``. Defaults are EVA CLIP
stats so existing EVA callers stay unchanged. DINOv2 callers must override them
with ImageNet stats ``(0.485, 0.456, 0.406)`` / ``(0.229, 0.224, 0.225)`` from
``benchmark.models.dinov2_extractor``.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import colorsys
from functools import lru_cache
from sklearn.decomposition import PCA

from benchmark.features.cell_phenotype import cell_type_series
from benchmark.features.window_grid import iter_windows
from benchmark.motifs.detect import coordinates_um

from benchmark.data.dataset import RegionData
from benchmark.features.window_grid import (
    DEFAULT_MIN_CELLS,
    DEFAULT_STEP_UM,
    DEFAULT_WINDOW_SIZE_UM,
    Window,
)

DEFAULT_IMAGE_SIZE = 224
# Typical cell radius ~4-5 µm on a 100 µm -> 224 px canvas (~9-11 px).
DEFAULT_CELL_RADIUS_UM = 4.5
DEFAULT_CELL_RADIUS_PX = int(round(DEFAULT_CELL_RADIUS_UM / DEFAULT_WINDOW_SIZE_UM * DEFAULT_IMAGE_SIZE))
DEFAULT_BACKGROUND_RGB: tuple[float, float, float] = (0.0, 0.0, 0.0)

# TODO: confirm exact pre-training normalization stats for the chosen EVA checkpoint
#       (e.g., OPENAI_CLIP_MEAN/STD = (0.48145466, 0.4578275, 0.40821073) /
#       (0.26862954, 0.26130258, 0.27577711) vs ImageNet mean/std).
EVA_CHANNEL_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
EVA_CHANNEL_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


def build_cell_type_palette(
    cell_types: Iterable[str],
) -> dict[str, tuple[float, float, float]]:
    """Assign each cell type ``t in {1, ..., C}`` a fixed, distinct RGB color in ``[0, 1]^3``.

    The mapping must be deterministic and shared across all folds and regions of
    a dataset (or globally across datasets if desired).

    # TODO: sort and deduplicate valid cell-type names (drop empty / 'nan' / 'None').
    # TODO: generate C maximally distinct RGB colors in [0, 1]^3 (e.g., evenly spaced
    #       HSV hues with fixed high saturation/value, or a deterministic colormap
    #       that avoids colliding with DEFAULT_BACKGROUND_RGB).
    # TODO: return ``{cell_type_name: (r, g, b)}``.
    """
    cleaned = sorted({
        str(ct).strip()
        for ct in cell_types
        if ct is not None and str(ct).strip() not in {"", "nan", "NaN", "None"}
    })
    n = len(cleaned)
    if n == 0:
        return {}
    palette: dict[str, tuple[float, float, float]] = {}
    # 使用等距色相 + 交替饱和度/明度，保证所有类别颜色明显区分且远离黑色背景 (0, 0, 0)
    for idx, name in enumerate(cleaned):
        hue = (idx / n) % 1.0
        sat = 0.85 if (idx % 2 == 0) else 0.65
        val = 0.95 if (idx % 3 != 2) else 0.78
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        palette[name] = (float(r), float(g), float(b))
    return palette


def _aligned_expression_matrix(
    region: RegionData,
    marker_names: Sequence[str],
) -> np.ndarray:
    n_cells = len(region.coordinates)
    cols = [str(m) for m in marker_names]
    if n_cells == 0 or not cols:
        return np.zeros((n_cells, len(cols)), dtype=np.float32)
    if region.expression is None:
        return np.zeros((n_cells, len(cols)), dtype=np.float32)
    aligned = region.expression.reindex(index=region.coordinates.index, columns=cols)
    filled = aligned.fillna(aligned.median(numeric_only=True)).fillna(0.0)
    return filled.to_numpy(dtype=np.float32)


def fit_expression_pca_rgb(
    train_regions: Sequence[RegionData],
    marker_names: Sequence[str],
) -> dict:
    """Optional alternative color encoder: fit 3-component PCA on training markers.

    Must be fit on **training regions only** inside each CV fold to avoid
    data leakage.
    """
    cols = [str(m) for m in marker_names]
    blocks = [_aligned_expression_matrix(r, cols) for r in train_regions if len(r.coordinates) > 0]
    if not blocks or len(cols) == 0:
        raise ValueError("fit_expression_pca_rgb requires non-empty training regions and markers.")
    mat = np.concatenate(blocks, axis=0)
    n_comp = min(3, mat.shape[1], mat.shape[0])
    pca = PCA(n_components=n_comp, random_state=0)
    proj = pca.fit_transform(mat).astype(np.float32)
    if n_comp < 3:
        proj = np.pad(proj, ((0, 0), (0, 3 - n_comp)), mode="constant")
    low = np.percentile(proj, 1.0, axis=0).astype(np.float32)
    high = np.percentile(proj, 99.0, axis=0).astype(np.float32)
    span = np.where((high - low) > 1e-6, high - low, 1.0).astype(np.float32)
    return {
        "marker_names": cols,
        "mean": pca.mean_.astype(np.float32),
        "components": pca.components_.astype(np.float32),
        "low": low,
        "span": span,
    }

# 使每种类别颜色更鲜明
def transform_expression_pca_rgb(
    region: RegionData,
    pca_state: dict,
    marker_names: Sequence[str],
) -> np.ndarray:
    """Project one region's cell expression vectors to RGB colors ``(N, 3)`` in ``[0, 1]``.

    # TODO: align ``region.expression`` to ``region.coordinates.index`` and ``marker_names``.
    # TODO: project using ``pca_state`` and clip/rescale each channel into [0, 1].
    # TODO: return float32 array of shape ``(N, 3)``.
    """
    mat = _aligned_expression_matrix(region, marker_names)
    if mat.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    centered = mat - np.asarray(pca_state["mean"], dtype=np.float32)
    proj = centered @ np.asarray(pca_state["components"], dtype=np.float32).T
    if proj.shape[1] < 3:
        proj = np.pad(proj, ((0, 0), (0, 3 - proj.shape[1])), mode="constant")
    low = np.asarray(pca_state["low"], dtype=np.float32)
    span = np.asarray(pca_state["span"], dtype=np.float32)
    rgb = np.clip((proj - low) / span, 0.0, 1.0)
    return rgb.astype(np.float32)

# 大小归一化
def normalize_eva_image(
    image_hwc: np.ndarray,
    mean: tuple[float, float, float] = EVA_CHANNEL_MEAN,
    std: tuple[float, float, float] = EVA_CHANNEL_STD,
) -> np.ndarray:
    """Channel-normalize an ``(H, W, 3)`` image in ``[0, 1]`` and return ``(3, H, W)`` float32.

    # TODO: subtract ``mean`` and divide by ``std`` per channel.
    # TODO: transpose from HWC to CHW and return ``np.float32``.
    """
    img = np.asarray(image_hwc, dtype=np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (img - mean_arr) / std_arr
    return np.transpose(norm, (2, 0, 1)).astype(np.float32, copy=False)

# 对每一个块进行编号
@lru_cache(maxsize=32)
def _disk_offsets(radius_px: int) -> tuple[np.ndarray, np.ndarray]:
    r = max(0, int(radius_px))
    grid = np.arange(-r, r + 1, dtype=np.int32)
    dy, dx = np.meshgrid(grid, grid, indexing="ij")
    mask = (dx * dx + dy * dy) <= (r * r)
    return dy[mask], dx[mask]

#翻译单个窗口
def rasterize_window(
    xy_um: np.ndarray,
    colors_rgb: np.ndarray,
    origin_um: np.ndarray,
    window_size_um: float = DEFAULT_WINDOW_SIZE_UM,
    image_size: int = DEFAULT_IMAGE_SIZE,
    radius_px: int = DEFAULT_CELL_RADIUS_PX,
    background: tuple[float, float, float] = DEFAULT_BACKGROUND_RGB,
) -> np.ndarray:
    """Render cells inside one window onto an ``(image_size, image_size, 3)`` RGB canvas.

    # TODO: map local cell coordinates to canvas pixels:
    #       ``p_i = (u_i - u_0) / window_size_um * image_size``
    #       ``q_i = (v_i - v_0) / window_size_um * image_size``
    #       (keep orientation consistent: column = p_i, row = q_i or flipped y).
    # TODO: initialize canvas of shape ``(image_size, image_size, 3)`` with ``background``.
    # TODO: draw each cell i as a filled disk of radius ``radius_px`` with color
    #       ``colors_rgb[i]`` (e.g., via precomputed disk offset mask in NumPy,
    #       PIL.ImageDraw.ellipse, or cv2.circle; document overlap order/determinism).
    # TODO: return float32 array in ``[0, 1]`` of shape ``(image_size, image_size, 3)``.
    """
    size = int(image_size)
    canvas = np.empty((size, size, 3), dtype=np.float32)
    canvas[:, :] = np.asarray(background, dtype=np.float32)
    xy = np.asarray(xy_um, dtype=np.float64)
    colors = np.asarray(colors_rgb, dtype=np.float32)
    if len(xy) == 0:
        return canvas
    u0, v0 = float(origin_um[0]), float(origin_um[1])
    scale = float(size) / float(window_size_um)
    # p_i -> 列坐标 (x), q_i -> 行坐标 (y)
    px = np.rint((xy[:, 0] - u0) * scale).astype(np.int32)
    py = np.rint((xy[:, 1] - v0) * scale).astype(np.int32)
    dy, dx = _disk_offsets(int(radius_px))
    for cx, cy, color in zip(px, py, colors):
        rows = cy + dy
        cols = cx + dx
        in_bounds = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
        if in_bounds.any():
            canvas[rows[in_bounds], cols[in_bounds]] = color
    return canvas

# 处理细胞类型调色板，细胞着色，并且做标准化
def rasterize_region_windows(
    region: RegionData,
    palette: dict[str, tuple[float, float, float]] | None = None,
    *,
    cell_colors_rgb: np.ndarray | None = None,
    window_size_um: float = DEFAULT_WINDOW_SIZE_UM,
    step_um: float = DEFAULT_STEP_UM,
    min_cells: int = DEFAULT_MIN_CELLS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    radius_px: int = DEFAULT_CELL_RADIUS_PX,
    background: tuple[float, float, float] = DEFAULT_BACKGROUND_RGB,
    normalize: bool = True,
    mean: tuple[float, float, float] = EVA_CHANNEL_MEAN,
    std: tuple[float, float, float] = EVA_CHANNEL_STD,
    windows: Sequence[Window] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Rasterize every non-empty window of a region.

    Returns ``(images, meta)`` where:
      - ``images`` has shape ``(K, 3, image_size, image_size)`` (if ``normalize=True``)
        or ``(K, image_size, image_size, 3)`` (if ``normalize=False``), dtype float32.
      - ``meta`` has columns ``window_id, cx_um, cy_um, n_cells`` aligned row-for-row
        with ``images``.

    ``mean`` / ``std`` default to EVA CLIP stats. DINOv2 callers must pass
    ImageNet stats explicitly.

    # TODO: reuse ``benchmark.motifs.detect.coordinates_um(region)`` for ``(u_i, v_i)``.
    # TODO: reuse ``benchmark.features.window_grid.iter_windows(region, window_size_um,
    #       step_um, min_cells)`` when ``windows is None``; omit windows with |C_w| == 0.
    # TODO: resolve per-cell RGB colors either from ``cell_colors_rgb`` (PCA mode) or
    #       by mapping ``benchmark.features.cell_phenotype.cell_type_series(region)``
    #       through ``palette`` (fallback color for unknown/missing cell types).
    # TODO: rasterize each window with ``rasterize_window`` and optionally normalize
    #       with ``normalize_eva_image``.
    # TODO: handle K == 0 cleanly (empty images tensor and empty DataFrame with columns).
    """
    meta_cols = ["window_id", "cx_um", "cy_um", "n_cells"]
    xy = coordinates_um(region)
    n_cells = len(xy)
    if cell_colors_rgb is not None:
        colors = np.asarray(cell_colors_rgb, dtype=np.float32)
        if colors.shape != (n_cells, 3):
            raise ValueError(f"cell_colors_rgb shape {colors.shape} != ({n_cells}, 3)")
    else:
        if palette is None:
            raise ValueError("Provide either `palette` or `cell_colors_rgb`.")
        fallback = (0.5, 0.5, 0.5)
        series = cell_type_series(region)
        if series is None:
            colors = np.tile(np.asarray(fallback, dtype=np.float32), (n_cells, 1))
        else:
            colors = np.asarray(
                [palette.get(str(v).strip(), fallback) for v in series.tolist()],
                dtype=np.float32,
            ).reshape(n_cells, 3)
    win_list = (
        list(windows)
        if windows is not None
        else iter_windows(
            region,
            window_size_um=window_size_um,
            step_um=step_um,
            min_cells=max(1, int(min_cells)),
        )
    )
    rendered: list[np.ndarray] = []
    meta_rows: list[dict] = []
    for win in win_list:
        mask = np.asarray(win.inside, dtype=bool)
        count = int(mask.sum())
        if count == 0:
            continue
        img_hwc = rasterize_window(
            xy[mask],
            colors[mask],
            win.origin_um,
            window_size_um=window_size_um,
            image_size=image_size,
            radius_px=radius_px,
            background=background,
        )
        img = normalize_eva_image(img_hwc, mean=mean, std=std) if normalize else img_hwc
        rendered.append(img)
        meta_rows.append({
            "window_id": int(win.window_id),
            "cx_um": float(win.center_um[0]),
            "cy_um": float(win.center_um[1]),
            "n_cells": count,
        })
    if not rendered:
        shape = (0, 3, int(image_size), int(image_size)) if normalize else (0, int(image_size), int(image_size), 3)
        return np.zeros(shape, dtype=np.float32), pd.DataFrame(columns=meta_cols)
    return np.stack(rendered, axis=0).astype(np.float32, copy=False), pd.DataFrame(meta_rows, columns=meta_cols)