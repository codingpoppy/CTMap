# Evaluating spatial domains

Run the tutorial first from the repository root with `python examples/tutorial.py`. It writes a table of predictions to `demo_output/domains.csv`. The examples below use the same 5,000 cells as the tutorial.

## Align the cells

Join labels by cell identifier before constructing a spatial graph. Array-based metric functions use row order. Compute each graph within a single tissue section.

```python
import pandas as pd
from ctmap import metrics

cells = pd.read_csv("examples/seed_153.csv", index_col="cell_id")
cuts = pd.read_csv("demo_output/domains.csv", index_col="cell_id")
assert cells.index.is_unique and cuts.index.is_unique
assert set(cells.index) == set(cuts.index)
obs = cells.join(cuts, validate="one_to_one")
```

`metrics.add_labels_from_csv` also imports a label column into an existing AnnData object. It matches observation IDs and protects existing columns by default.

## Partition agreement and matching

```python
scores = metrics.compute_label_agreement_metrics(obs, "k5", "GT_k5")
print(scores["AMI"], scores["V_measure"])
matches, counts = metrics.match_clusters_to_ground_truth(obs, "k5", "GT_k5")
print(matches[["k5", "matched_GT_k5", "cluster_fraction", "gt_fraction"]])
mapped, report, mapping = metrics.map_labels_to_reference(
    obs["GT_k5"], obs["k5"], one_to_one=True
)
print(report[["target_label", "mapped_label", "accepted", "jaccard"]])
```

- Partition scores use the second column as the reference for homogeneity and completeness. Other outputs include adjusted Rand index and normalized mutual information. Label names can differ across the partitions.
- `match_clusters_to_ground_truth` chooses the reference region with the largest cell overlap for each inferred cluster independently. Several clusters can match one reference region.
- `map_labels_to_reference` uses Jaccard overlap and defaults to a one-to-one linear assignment. Set `one_to_one=False` for independent choices. The default minimum Jaccard score is 0.05. Check `accepted` for each target before interpreting the mapping. A centroid-distance filter requires coordinates.

## Spatial continuity

```python
xy = obs[["x", "y"]].to_numpy()
graph = metrics.build_spatial_knn_graph(xy, n_neighbors=8)
labels = obs["k5"]
print(metrics.fide_score(labels, graph))
print(metrics.spatial_edge_continuity(labels, graph))
print(metrics.compute_spatial_fragmentation(labels, neighbors=graph, n_neighbors=8))
```

FIDE averages the per-domain F1 scores of the labels at the two ends of each undirected edge. The same-edge fraction measures the proportion of edges whose endpoints carry the same label. Each edge is counted once, regardless of its weight. Self-edges and edges touching missing labels are excluded. To average FIDE across sections, supply a block-diagonal graph and corresponding section IDs to `mean_fide_score` using `groups`.

`metrics.local_edge_agreement_gain(labels, component_idx, target_label, graph)` measures the effect of a proposed label change using only edges touching that set of cells. It leaves the original labels intact.

Fragmentation counts connected components within each label. It reports the fraction of cells in singleton or small components and requires complete labels. With a precomputed graph, supply its neighborhood size for the output metadata.

## Hierarchical agreement

```python
ks = [5, 4, 3, 2]
pred = [f"k{k}" for k in ks]
truth = [f"GT_k{k}" for k in ks]
purity = metrics.compute_gt_hierarchy_consistency(obs, pred, truth)
dice = metrics.compute_gt_hierarchy_consistency_dice(obs, pred, truth)
print(purity["lineage_summary"], dice["merge_summary"])
triplets = metrics.compute_persistent_triplet_agreement(
    obs, pred, truth, k_values=ks
)
print(triplets["ranked_score"], triplets["relative_score"])
```

Supply the columns from fine to coarse. Use nested raw cuts for lineage and boundary diagnostics. An independently computed dynamic or cleaned partition can break nesting. Inspect the reference parent mappings and the number of evaluable merges before interpreting a crossing rate.

The purity and Dice functions assign a reference depth and label to each inferred domain. They summarize whether cells move toward coarser reference depths and whether merged domains cross a reference parent boundary. A default purity threshold of 0.8 or Dice threshold of 0.15 controls assignment. These diagnostics depend on the chosen thresholds.

Persistent triplet agreement accepts nonnested predictions. Each predicted column must correspond to the reference at the same resolution. The reference must be nested. The ranked score requires all pairwise meeting stages within a reference-region triple to match. The relative score considers only which pair met first. A shared root is implicit. These scores and the label mappings above are separate from the manuscript's rooted Robinson–Foulds analysis.


## Check a hierarchy and compare two matched trees

The tutorial exports all fixed cuts. Check the number of groups and the nesting of each finer group inside one coarser group.

```python
import ctmap
print(ctmap.validate_hierarchy_columns(cuts, base_col="", K=5))
```

Use `base_col="CTMap_leaf"` for original columns named `CTMap_leaf_k1`, etc. With `raise_on_fail=False`, the function returns a report for invalid columns. Keep post hoc or cleaned partitions outside the sequence of fixed cuts.

For two rooted trees whose leaves have already been matched one-to-one, `rooted_rf_distance` counts nontrivial clades appearing in only one tree. Supply the same matched names in each linkage's own leaf order. Missing, repeated or unmatched names raise an error.

```python
import numpy as np
tree = np.array([[0, 1, 0.2, 2], [2, 3, 0.3, 2], [4, 5, 0.8, 4]])
same = metrics.rooted_rf_distance(
    tree, tree, inferred_labels=["A", "B", "C", "D"],
    reference_labels=["B", "A", "D", "C"]
)
assert same == 0
```

This helper implements the unscaled distance on a matched pair. For automatic leaf matching, evaluation of saved CTMap or Novae fits and recovery status, see the [simulation scoring guide](../analysis/metrics/simulation/README.md).
