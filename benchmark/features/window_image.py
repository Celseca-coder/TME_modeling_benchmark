"""Place one region's windows on the 50 µm grid they were cut from.

Each window becomes one spatial location. The feature vector is the channel
stack at that location: composition, density, mixing, and point pattern are
channels of ``x_w``, not a separate Grad-CAM axis. Cells with no window stay
the zero vector. The region is not a graph.
"""
from __future__ import annotations

import numpy as np

from benchmark.features.window_grid import DEFAULT_STEP_UM


def layout_window_image(
    cx_um: np.ndarray,
    cy_um: np.ndarray,
    features: np.ndarray,
    step_um: float = DEFAULT_STEP_UM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(image, mask, flat_index)``.

    ``image`` has shape ``(channels, height, width)`` and ``mask`` is true
    only at cells that hold a window. ``flat_index[i]`` is the raveled cell of
    window ``i``. A finite center snaps to the nearest 50 µm lattice point.
    Two windows that land on the same cell are shifted to the next free column
    so each window still owns one location.
    """
    values = np.asarray(features, dtype=np.float32)
    cx = np.asarray(cx_um, dtype=float)
    cy = np.asarray(cy_um, dtype=float)
    count, channels = values.shape
    if count == 0:
        empty = np.zeros((channels, 0, 0), dtype=np.float32)
        return empty, np.zeros((0, 0), dtype=bool), np.zeros(0, dtype=np.int64)
    finite = np.isfinite(cx) & np.isfinite(cy)
    columns = np.zeros(count, dtype=int)
    rows = np.zeros(count, dtype=int)
    if finite.any():
        step = float(step_um)
        columns[finite] = np.rint((cx[finite] - np.min(cx[finite])) / step).astype(int)
        rows[finite] = np.rint((cy[finite] - np.min(cy[finite])) / step).astype(int)
        occupied: set[tuple[int, int]] = set()
        for index in np.flatnonzero(finite):
            cell = (int(rows[index]), int(columns[index]))
            while cell in occupied:
                cell = (cell[0], cell[1] + 1)
            rows[index], columns[index] = cell
            occupied.add(cell)
        next_column = int(columns[finite].max()) + 1
    else:
        next_column = 0
    for index in np.flatnonzero(~finite):
        columns[index] = next_column
        rows[index] = 0
        next_column += 1
    height = int(rows.max()) + 1
    width = int(columns.max()) + 1
    image = np.zeros((channels, height, width), dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    image[:, rows, columns] = np.nan_to_num(values, nan=0.0).T
    mask[rows, columns] = True
    flat = (rows * width + columns).astype(np.int64)
    return image, mask, flat
