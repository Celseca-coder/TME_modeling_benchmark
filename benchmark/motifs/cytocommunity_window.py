"""Window composition from the voted cell labels of one region.

The windows are the same 100 µm grid used by the other window scores
(``benchmark.features.window_grid.iter_windows``). Each window stores the
proportion of its cells in every TCN:

    c_{w,j} = (1 / m_w) * #{i in w : y_i^final = j}

``m_w`` is the number of cells in that window. The integer ids are categories.
They are not averaged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.data.dataset import RegionData
from benchmark.features.window_grid import iter_windows


def window_scores(
    region: RegionData,
    cell_labels: np.ndarray,
    n_communities: int = 10,
) -> pd.DataFrame:
    """One row per window.

    Columns are ``window_id``, ``cx_um``, ``cy_um``, ``n_cells``, then
    ``prop_0`` ... ``prop_{K-1}``. ``prop_j`` is the share of cells whose
    voted id is ``j``. Ids at or above ``n_communities`` get their own columns
    so every cell is counted. An empty window has missing proportions.
    """
    labels = np.asarray(cell_labels)
    n_total = len(region.coordinates)
    if labels.shape != (n_total,):
        raise ValueError(
            f"cell_labels must have shape ({n_total},), got {labels.shape}."
        )
    if int(n_communities) < 1:
        raise ValueError("n_communities must be positive.")

    integer_labels = np.asarray(labels, dtype=int)
    if integer_labels.size and int(integer_labels.min()) < 0:
        raise ValueError("cell labels must be non-negative ids.")
    highest = int(integer_labels.max()) if integer_labels.size else -1
    width = max(int(n_communities), highest + 1)
    prop_cols = [f"prop_{j}" for j in range(width)]
    columns = ["window_id", "cx_um", "cy_um", "n_cells", *prop_cols]
    labels = integer_labels

    rows: list[dict[str, object]] = []
    for window in iter_windows(region):
        mask = np.asarray(window.inside, dtype=bool)
        count = int(mask.sum())
        if count == 0:
            props = [np.nan] * width
        else:
            counts = np.bincount(labels[mask], minlength=width).astype(float)
            props = (counts / count).tolist()
        row: dict[str, object] = {
            "window_id": int(window.window_id),
            "cx_um": float(window.center_um[0]),
            "cy_um": float(window.center_um[1]),
            "n_cells": count,
        }
        row.update(zip(prop_cols, props))
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)
