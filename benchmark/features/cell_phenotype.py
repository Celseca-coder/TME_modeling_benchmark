"""Node-feature matrix X for one region.

Rows follow ``region.coordinates``. Columns are the phenotype channels:
cell-type indicators and marker expression. Their count is m.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


from benchmark.data.dataset import RegionData


def phenotype_matrix(region: RegionData) -> tuple[np.ndarray, list[str]]:
    """Return ``(X, channel_names)`` with ``X`` shaped ``(N, m)``.

    # TODO: align expression and cell_types to region.coordinates.index.
    # TODO: one-hot the cell-type column. Use the types present in this region;
    #       unsupervised mode has no external label vocabulary.
    # TODO: append the marker columns from region.expression. Median-fill
    #       missing expression inside this region. Do not standardize with
    #       another region's statistics.
    # TODO: N == 0 returns shape (0, m) once m is known, or (0, 0) when the
    #       region has neither types nor markers.
    """
    target_index = region.coordinates.index
    N=len(target_index)
    feature_blocks=[]
    channel_names=[]
    if hasattr(region, "cell_types") and region.cell_types is not None:
        ct_aligned = region.cell_types.reindex(target_index)
        if isinstance(ct_aligned, pd.Series):
            ct_series = ct_aligned
        elif "cell_type" in ct_aligned.columns:
            ct_series = ct_aligned["cell_type"]
        elif len(ct_aligned.columns):
            ct_series = ct_aligned.iloc[:, 0]
        else:
            ct_series = None
        if ct_series is None:
            ct_dummies = pd.DataFrame(index=target_index)
        else:
            # 仅使用该 region 内存在的类别进行 One-hot 编码 (pd.get_dummies 默认行为)
            ct_dummies = pd.get_dummies(ct_series, dummy_na=False)
        
        if not ct_dummies.empty:
            feature_blocks.append(ct_dummies)
            # 添加命名前缀以区分
            channel_names.extend([f"cell_type_{col}" for col in ct_dummies.columns])
    if hasattr(region, 'expression') and region.expression is not None:
        # 对齐索引
        expr_aligned = region.expression.reindex(target_index)
        
        # 使用当前 region 内部的中位数填充缺失值 (Median-fill)
        expr_filled = expr_aligned.fillna(expr_aligned.median())
        
        # 如果某一种 marker 在整个 region 里全为 NaN，中位数也会是 NaN，
        # 为了程序的鲁棒性，将其补零。
        expr_filled = expr_filled.fillna(0.0)
        
        if not expr_filled.empty:
            feature_blocks.append(expr_filled)
            channel_names.extend([str(col) for col in expr_filled.columns])

    # 3. 处理 N=0 或无特征 (m=0) 的边界情况
    if not feature_blocks:
        return np.empty((N, 0), dtype=np.float32), []
        
    # 水平拼接所有特征
    # 由于前面都已经基于 target_index 做过 reindex，直接 concat 即可
    X_df = pd.concat(feature_blocks, axis=1)
    
    if N == 0:
        return np.empty((0, X_df.shape[1]), dtype=np.float32), channel_names

    return X_df.to_numpy(dtype=np.float32), channel_names


def cell_type_series(region: RegionData) -> pd.Series | None:
    """The cell-type column aligned to ``region.coordinates.index``."""
    if not hasattr(region, "cell_types") or region.cell_types is None:
        return None
    aligned = region.cell_types.reindex(region.coordinates.index)
    if isinstance(aligned, pd.Series):
        return aligned
    if "cell_type" in aligned.columns:
        return aligned["cell_type"]
    if len(aligned.columns):
        return aligned.iloc[:, 0]
    return None


def phenotype_matrix_fixed(
    region: RegionData,
    type_levels: list[str],
    marker_names: list[str],
) -> np.ndarray:
    """X with a shared column order so one GCN can score every region in a fold."""
    n_cells = len(region.coordinates)
    blocks: list[np.ndarray] = []
    if type_levels:
        series = cell_type_series(region)
        indicators = np.zeros((n_cells, len(type_levels)), dtype=np.float32)
        if series is not None:
            lookup = {level: index for index, level in enumerate(type_levels)}
            for row, value in enumerate(series.astype(str).tolist()):
                column = lookup.get(value)
                if column is not None:
                    indicators[row, column] = 1.0
        blocks.append(indicators)
    if marker_names:
        if region.expression is None:
            filled = np.zeros((n_cells, len(marker_names)), dtype=np.float32)
        else:
            aligned = region.expression.reindex(index=region.coordinates.index, columns=marker_names)
            filled_frame = aligned.fillna(aligned.median(numeric_only=True)).fillna(0.0)
            filled = filled_frame.to_numpy(dtype=np.float32)
        blocks.append(filled)
    if not blocks:
        return np.empty((n_cells, 0), dtype=np.float32)
    return np.concatenate(blocks, axis=1)