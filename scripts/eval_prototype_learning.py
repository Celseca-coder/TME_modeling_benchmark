#!/usr/bin/env python
"""Score learned prototypes against real motifs. This does not train ProtoMIL.

The overlap math lives in ``benchmark.motifs.prototype_learning``. This entry
point is the section runner. It does not draw a pool or read checkpoints yet.

TODO
----
1. For each method, build a 500-unit pool with ``construct_sample_pool``
   (high-activation cap 100, then region × density stratified fill, seed 0).
   Record that method's native unit.
2. Load scores on that pool:
   ``load_protomil_similarities``, ``load_space_gm_community_scores``,
   ``load_shap_cluster_scores``.
3. Motif columns are the existing ``score_used`` via ``motif_scores_from_table``.
4. Call ``score_prototypes_against_motifs`` and ``save_overlap_heatmap``.
5. Leave crossing as pending until ``map_units_to_cells`` reports unit size
   on a shared cell support.
"""
from __future__ import annotations

import sys


def main() -> None:
    raise SystemExit(
        "TODO: PrototypeLearning is not wired to checkpoints yet.\n"
        "Pool: construct_sample_pool, target 500, high-activation cap 100, seed recorded.\n"
        "Scores: load_protomil_similarities, load_space_gm_community_scores, "
        "load_shap_cluster_scores.\n"
        "Motifs: motif_scores_from_table reads score_used and does not rescore.\n"
        "Report: score_prototypes_against_motifs, then save_overlap_heatmap.\n"
        "Crossing: map_units_to_cells before interpreting entropy or purity.\n"
    )


if __name__ == "__main__":
    sys.exit(main())
