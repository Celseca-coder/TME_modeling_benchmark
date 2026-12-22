"""One cell graph per region, then a 3-hop subgraph per center cell.

Official SPACE-GM graph, not a radius graph and not
``SpaceGMGraphBuilder`` (Delaunay pruned at 50 μm, one-hot node features).

Every cell is a node. Column 0 of ``c_i`` is the integer cell-type id.
Biomarker expression, neighborhood composition, and the centroid occupy the
remaining columns. Edges are the Delaunay triangulation of the centroids.
An edge is ``neighbor`` when the centroid distance is below 20.76 μm and
``distant`` otherwise. Both kinds of edge stay in the graph.

The subgraph of center ``i`` keeps cells reachable in 3 hops and within 200
pixels of ``i`` (75.5 μm at the CODEX default 0.3775 μm per pixel).
``FeatureMask`` keeps the type id and sets every other column to 0.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, QhullError

NEIGHBOR_EDGE_UM = 20.76
SUBGRAPH_HOPS = 3
SUBGRAPH_RADIUS_PX = 200.0
CODEX_UM_PER_PIXEL = 0.3775

EDGE_TYPE_MAP = {"neighbor": 0, "distant": 1}

# 连边
def _delaunay_edges(coordinates_px: np.ndarray) -> np.ndarray:
    """Return undirected Delaunay edges as a (2, E) directed int64 array without self-loops."""
    n_nodes = len(coordinates_px)
    if n_nodes < 2:
        return np.empty((2, 0), dtype=np.int64)
    if n_nodes == 2:
        return np.array([[0, 1], [1, 0]], dtype=np.int64)

    edge_set: set[tuple[int, int]] = set()
    try:
        # 劳德内三角剖分
        tri = Delaunay(coordinates_px)
        for simplex in tri.simplices:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                u, v = int(simplex[a]), int(simplex[b])
                if u != v:
                    edge_set.add((u, v))
                    edge_set.add((v, u))
    except QhullError:
        # Fallback when all centroids are collinear: connect adjacent points along the line
        order = np.lexsort((coordinates_px[:, 1], coordinates_px[:, 0]))
        for idx in range(n_nodes - 1):
            u, v = int(order[idx]), int(order[idx + 1])
            edge_set.add((u, v))
            edge_set.add((v, u))

    if not edge_set:
        return np.empty((2, 0), dtype=np.int64)

    edges = sorted(edge_set)
    return np.array(edges, dtype=np.int64).T


def build_region_graph(
    coordinates_px: np.ndarray,
    cell_type_ids: np.ndarray,
    biomarker: np.ndarray,
    neighborhood_composition: np.ndarray,
    microns_per_pixel: float = CODEX_UM_PER_PIXEL,
) -> dict:
    """Return the region graph. Keys are fixed so the GNN and the explainer agree.

    # TODO: every cell is a node. Do not drop a cell because it is far from the others.
    # TODO: column 0 of ``x`` is the integer cell-type id. Append biomarker
    #       expression, neighborhood composition, and the centroid in pixels.
    # TODO: edges are the Delaunay triangulation of the centroids, with no self-loops.
    # TODO: label an edge ``neighbor`` when the centroid distance is below
    #       ``NEIGHBOR_EDGE_UM`` and ``distant`` otherwise. Keep both labels.
    # TODO: distance uses ``microns_per_pixel``. 20.76 μm is 55 px only at 0.3775.
    """
    coordinates = np.asarray(coordinates_px, dtype=np.float64)
    n_cells = int(coordinates.shape[0])
    type_ids = np.asarray(cell_type_ids, dtype=np.float32).reshape(n_cells, 1)
    markers = np.zeros((n_cells, 0), dtype=np.float32) if np.asarray(biomarker).size == 0 else np.asarray(biomarker, dtype=np.float32)
    composition = np.zeros((n_cells, 0), dtype=np.float32) if np.asarray(neighborhood_composition).size == 0 else np.asarray(neighborhood_composition, dtype=np.float32)
    features = np.concatenate([type_ids, markers, composition, coordinates.astype(np.float32)], axis=1)
    edges = _delaunay_edges(coordinates)
    if edges.size == 0:
        edge_type = np.zeros(0, dtype=np.int64)
    else:
        delta = coordinates[edges[0]] - coordinates[edges[1]]
        distance_um = np.linalg.norm(delta, axis=1) * float(microns_per_pixel)
        edge_type = np.where(distance_um < NEIGHBOR_EDGE_UM, EDGE_TYPE_MAP["neighbor"], EDGE_TYPE_MAP["distant"]).astype(np.int64)
    return {
        "x": features,
        "edge_index": edges,
        # 包含neighbor和distant
        "edge_type": edge_type,
        "coordinates_px": coordinates.astype(np.float32),
    }


def feature_mask(features: np.ndarray) -> np.ndarray:
    """Keep the type id and set every other column to 0.

    # TODO: column 0 is unchanged. Columns 1: become 0.
    # TODO: an empty graph returns shape (0, n_features).
    """
    masked = np.array(features, dtype=np.float32, copy=True)
    if masked.size == 0:
        return masked.reshape(0, features.shape[1] if features.ndim == 2 else 0)
    masked[:, 1:] = 0
    return masked


def three_hop_subgraph(
    graph: dict,
    center: int,
    microns_per_pixel: float = CODEX_UM_PER_PIXEL,
) -> dict:
    """Induced 3-hop subgraph around ``center``.

    # TODO: start at ``center`` and walk ``SUBGRAPH_HOPS`` steps on every edge,
    #       including ``distant`` edges.
    # TODO: drop a reached cell when its distance to ``center`` is at least
    #       ``SUBGRAPH_RADIUS_PX`` pixels. 75.5 μm is that radius at 0.3775 μm/px.
    # TODO: ``C`` is ``feature_mask`` applied to the rows of the kept cells.
    # TODO: ``A`` is the induced adjacency, relabeled to this subset.
    # TODO: record ``center_local`` after relabeling. The same cell keeps the
    #       same type id in every subgraph that contains it.
    """
    del microns_per_pixel  # radius below is already in pixels
    features = graph["x"]
    edges = graph["edge_index"]
    n_cells = int(features.shape[0])
    neighbors: list[list[int]] = [[] for _ in range(n_cells)]
    if edges.size:
        for source, target in edges.T:
            neighbors[int(source)].append(int(target))
    seen = {int(center)}
    frontier = [int(center)]
    for _ in range(SUBGRAPH_HOPS):
        nxt: list[int] = []
        for node in frontier:
            for other in neighbors[node]:
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        frontier = nxt
    origin = graph["coordinates_px"][int(center)]
    kept = [
        node for node in sorted(seen)
        if float(np.linalg.norm(graph["coordinates_px"][node] - origin)) < SUBGRAPH_RADIUS_PX
    ]
    if int(center) not in kept:
        kept.append(int(center))
        kept.sort()
    global_index = np.asarray(kept, dtype=np.int64)
    local = {int(node): index for index, node in enumerate(global_index)}
    if edges.size:
        pairs = [
            (local[int(source)], local[int(target)])
            for source, target in edges.T
            if int(source) in local and int(target) in local
        ]
        induced = np.asarray(pairs, dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)
    else:
        induced = np.empty((2, 0), dtype=np.int64)
    return {
        "C": feature_mask(features[global_index]),
        "edge_index": induced,
        "center_local": int(local[int(center)]),
        "global_index": global_index,
    }

# 三跳子图
def precompute_three_hop_subgraphs(graph: dict) -> dict[str, np.ndarray]:
    """Pack every cell-centered neighborhood, building the adjacency only once."""
    features = graph["x"]
    edges = graph["edge_index"]
    coordinates = graph["coordinates_px"]
    n_cells = int(features.shape[0])
    neighbors: list[list[int]] = [[] for _ in range(n_cells)]
    if edges.size:

        
        for source, target in edges.T:
            neighbors[int(source)].append(int(target))

    node_parts: list[np.ndarray] = []
    edge_parts: list[np.ndarray] = []
    node_offsets = [0]
    edge_offsets = [0]
    for center in range(n_cells):
        seen = {center}
        frontier = [center]
        for _ in range(SUBGRAPH_HOPS):
            next_frontier: list[int] = []
            for node in frontier:
                for other in neighbors[node]:
                    if other not in seen:
                        seen.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
        origin = coordinates[center]
        kept = np.asarray([
            node for node in sorted(seen)
            if float(np.linalg.norm(coordinates[node] - origin)) < SUBGRAPH_RADIUS_PX
        ], dtype=np.int32)
        if center not in kept:
            kept = np.sort(np.append(kept, center))
        local = {int(node): index for index, node in enumerate(kept)}
        local_edges = [
            (local[node], local[target])
            for node in kept.tolist()
            for target in neighbors[node]
            if target in local
        ]
        node_parts.append(kept)
        edge_parts.append(
            np.asarray(local_edges, dtype=np.int32).T
            if local_edges else np.empty((2, 0), dtype=np.int32)
        )
        node_offsets.append(node_offsets[-1] + len(kept))
        edge_offsets.append(edge_offsets[-1] + len(local_edges))

    return {
        "global_index": np.concatenate(node_parts) if node_parts else np.empty(0, dtype=np.int32),
        "node_offsets": np.asarray(node_offsets, dtype=np.int64),
        "edge_index": np.concatenate(edge_parts, axis=1) if edge_parts else np.empty((2, 0), dtype=np.int32),
        "edge_offsets": np.asarray(edge_offsets, dtype=np.int64),
    }

# 打包还原成模型能用的子图列表
def materialize_three_hop_subgraphs(graph: dict, cache: dict[str, np.ndarray]) -> list[dict]:
    """Attach type ids to cached topology; all other masked feature columns are zero."""
    nodes = cache["global_index"]
    node_offsets = cache["node_offsets"]
    edges = cache["edge_index"]
    edge_offsets = cache["edge_offsets"]
    return [
        {
            "C": graph["x"][nodes[node_offsets[index]:node_offsets[index + 1]], :1],
            "edge_index": edges[:, edge_offsets[index]:edge_offsets[index + 1]],
            "center_local": int(np.searchsorted(
                nodes[node_offsets[index]:node_offsets[index + 1]], index,
            )),
            "global_index": nodes[node_offsets[index]:node_offsets[index + 1]],
        }
        for index in range(len(node_offsets) - 1)
    ]


def neighborhood_signature(coordinates_px: np.ndarray) -> str:
    coordinates = np.ascontiguousarray(
        np.asarray(coordinates_px, dtype=np.float32),
        dtype=np.float64,
    )
    digest = hashlib.sha256()
    digest.update(f"{SUBGRAPH_HOPS}:{SUBGRAPH_RADIUS_PX}".encode("ascii"))
    digest.update(coordinates.tobytes())
    return digest.hexdigest()


def neighborhood_cache_path(cache_dir: str | Path, dataset: str, region_id: str) -> Path:
    region_key = hashlib.sha256(str(region_id).encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / dataset / f"{region_key}.npz"


def save_neighborhood_cache(path: str | Path, graph: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    packed = precompute_three_hop_subgraphs(graph)
    temporary = destination.with_name(destination.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(neighborhood_signature(graph["coordinates_px"])),
        **packed,
    )
    temporary.replace(destination)


def load_neighborhood_cache(path: str | Path, coordinates_px: np.ndarray) -> dict[str, np.ndarray]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing SPACE-GM neighborhood cache: {source}")
    with np.load(source, allow_pickle=False) as packed:
        signature = str(packed["signature"].item())
        expected = neighborhood_signature(coordinates_px)
        if signature != expected:
            raise ValueError(f"Stale SPACE-GM neighborhood cache: {source}")
        return {key: packed[key] for key in ("global_index", "node_offsets", "edge_index", "edge_offsets")}
