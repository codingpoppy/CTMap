# Choosing the initial number of components

`select_k` compares candidate **initial mixture sizes** (K) in one section. The recommendation uses the observed counts, the model fit and the spatial graph. No reference anatomy is needed. A fixed number of domains in a partition (k) is a separate choice. After a fit, use `result.cut(k)` to examine coarser levels of its hierarchy.

## Run the screen

From the repository root, run the following example after installing CTMap.

```python
import pandas as pd
import ctmap

cells = pd.read_csv("examples/seed_153.csv", index_col="cell_id",
                    float_precision="round_trip")
xy = cells[["x", "y"]]
types = cells["cell_type"]
screen = ctmap.select_k(xy, types, candidates=[3, 4, 5])

print(screen.recommended_k, screen.decision["reason"])
print(screen.decision["failed_filters_by_k"])
print(screen.summary[["K", "actual_k", "n_effective_clusters",
                      "posterior_margin_median", "FIDE", "eligible"]])
result = screen.result
print(len(result.leaf_counts), "occupied domains in the refit")
```

The screen builds one neighborhood count table and one spatial graph for the section. It fits each distinct K once, using at most 100 iterations each for the pilot, main fit and inner optimizer by default. Supply `candidate_options` to change the screen alone. By default the recommended K is then fitted again with the standard limits or your explicit fit settings. With `refit=False`, `screen.result` is `None` and the diagnostics remain available.

The defaults for `ctmap.fit` and the study analyses continue to use a specified K. This optional example does not reproduce how K was chosen for any of the manuscript datasets.

## Interpret the recommendation

The rule chooses the largest K that passes all checks. If every candidate fails, the rule selects the smallest K among those that fail the fewest checks. Inspect `screen.decision["eligible_ks"]` and `screen.decision["failed_filters_by_k"]` before interpreting the fallback. The thresholds are heuristics and can exclude rare, genuine domains, especially in small sections.

| Default check | Passing value |
| --- | --- |
| Number of occupied components with at least 50 cells divided by requested K | ≥ 0.80 |
| Fraction of cells assigned to components with fewer than 50 cells | ≤ 0.10 |
| Median difference between the two largest posterior weights per cell | ≥ 0.10 |
| Median posterior weight of the assigned component | ≥ 0.60 |
| Fraction of component pairs with base-two Jensen–Shannon divergence below 0.03 between fitted neighborhood profiles | ≤ 0.15 |
| Fraction of cells in connected groups of at most three cells sharing the same assigned label | ≤ 0.05 |

`actual_k` is the number of retained components after pruning. Some retained components can have no assigned cells. The number of occupied domains is the number of leaves used to construct the tree. `n_effective_clusters` counts occupied components meeting the minimum size. A short screen and a longer refit can differ on all three quantities.

## Customize the checks

```python
screen = ctmap.select_k(
    xy, types,
    candidates=[3, 4, 5],
    n_neighbors=8,
    spatial_k=8,
    small_cluster_min_cells=25,
    thresholds={"min_effective_k_fraction": 0.9,
                "max_tiny_component_cell_fraction": 0.10},
    refit=False,
)
```

- `n_neighbors` fixes the neighborhood size used for cell-type counts. Omit it for automatic selection. `neighborhood_options` forwards search settings to `suggest_neighbors`. For example, pass `{"candidates": [5, 8, 14]}`. Use `include_self=True` to include the focal cell in the total.
- `spatial_k` controls the separate symmetric graph for the spatial diagnostics. The study runner uses eight nearest other cells by default, capped at the number available. `tiny_component_max_size` and `theta_redundancy_jsd_threshold` change the definitions of tiny groups and redundant profile pairs.
- `thresholds` accepts the criterion names in `suggest_ctmap_k_from_summary`. The six defaults are listed in `screen.decision["thresholds"]`. Optional minima are `min_fide`, `min_spatial_same_edge_fraction` and `min_delta_loglik_per_count`. The last compares successive candidate sizes in increasing order and treats the smallest candidate as the baseline.
- To try different cutoffs without fitting again, call `ctmap.suggest_ctmap_k_from_summary(screen.summary, min_posterior_margin_median=0.15)`. This returns a fresh decision dictionary and leaves the existing refit unchanged.

## Inspect a fit directly

```python
posterior = ctmap.compute_posterior_summary(
    result.memberships, assigned_labels=result.leaf
)
redundancy = ctmap.compute_theta_redundancy(
    result.profiles, cluster_order=result.profiles.index
)
```

The posterior summary preserves the stored weights after pruning. An assigned label absent from the retained columns receives a missing value. Use the original zero-based component assignments in `result.leaf`. The one-based labels from a tree cut can refer to different components.

`compute_theta_redundancy` compares rows when the specified cluster order matches the row count. Without a cluster order it accepts the earlier array convention of types in rows and components in columns. For a full summary, pass the fitted object and the same count matrix to `summarize_ctmap_fit_for_k`, along with `requested_k` and, optionally, `coords`.
