# Cut a completed dendrogram

A dynamic cut can split different branches at different heights. The number of initial mixture components, the number of occupied leaves and the number of groups returned by the cut can all differ.

Install the optional dependency with `python -m pip install ".[dynamic]"`. Dynamic cutting runs separately from fitting and leaves the fitted tree and raw cuts intact. It needs the leaf-by-type **counts of assigned focal cells** to pool groups in proportion to their sizes.

## Use a fit in memory

```python
details = result.dynamic_cut(return_details=True)
dynamic = details["cell_labels"]
print(dynamic.name, details["n_domains"])
print(details["leaf_table"])
```

`result.dynamic_cut()` returns just the cell-indexed Series. The fixed cut `result.cut(14)` instead reverses the merge sequence until there are 14 groups. Even if a dynamic cut also yields 14 groups, their membership can differ.

## Use saved outputs

After running `python examples/tutorial.py` from the repository root, try the following on the example.

```bash
python analysis/dynamic_cut.py demo_output results/example_dynamic
```

```python
import ctmap
posthoc = ctmap.cut_saved_tree("demo_output")
print(posthoc["cell_labels"].value_counts())
```

The reader accepts one complete set of CSVs per directory.

| Source | Linkage | Focal cell counts | Cell assignments | Optional leaf distances |
| --- | --- | --- | --- | --- |
| Current | `tree.csv` | `leaf_counts.csv` | `domains.csv` with `cell_id` and `leaf` | `leaf_distances.csv` |
| Original | `tree_linkage_jsd.csv` | `leaf_by_hierarchy_cell_type_counts.csv` | `obs_labels.csv` with `cell_id` and `CTMap_leaf` | `tree_distance_jsd.csv` |

Preserve the original count-table row order. It defines leaf indices in the linkage. The reader checks the per-leaf totals against cell assignments. It verifies a stored distance matrix against the ordered leaf counts or reconstructs just the distances if the matrix is absent. The linkage is read directly.

## Check a cut

The optional `--expect-k` flag checks the observed number of groups after a single cut. If the count differs, the command preserves the result and exits with an error. It does not tune the cut parameters. Two partitions with the same number of groups may assign cells differently.

The output directory must be new. It receives three files.

- `dynamic_domains.csv` contains cell IDs and a column named for the observed count, such as `dynamic_k14`.
- `dynamic_leaves.csv` gives each leaf's initial group, small-branch label and final domain.
- `dynamic_settings.json` records the cut parameters, observed count, group radii, divergence threshold and decisions for initially unresolved leaves.

## How the algorithm assigns leaves

Dynamic Tree Cut detects branches using the completed linkage and the pairwise Jensen–Shannon divergences. CTMap disables the library's PAM reassignment step. A positive label defines an initial group. A zero label marks a leaf for further assignment.

CTMap pools the focal cell counts in each established group. The group radius is the largest divergence between one member and the pooled remainder of that group. The threshold is the mean radius across groups multiplied by the specified factor. CTMap then considers each unresolved singleton or small branch. Among the closest groups by minimum cophenetic distance, it selects the group with the smallest divergence from the unresolved unit. Original group profiles and radii remain fixed during assignment.

| Python parameter | CLI option | Function default |
| --- | --- | --- |
| `min_cluster_size` | `--min-cluster-size` | 2 leaves |
| `deep_split` | `--deep-split` | 2, on a scale of 0–4 |
| `cut_height` | `--cut-height` | Selected by Dynamic Tree Cut |
| `alpha` | `--radius-multiplier` | 1.1, independent of the EM penalty |
| `alpha=None` | `--no-threshold` | Disables the threshold when requested |
| `above_threshold_action` | `--above-threshold-action` | `new_group` keeps a rejected unit separate. `assign_local` assigns it locally and flags the decision. |
| `respect_small_clusters` | `--split-small-branches` | True. The flag processes unresolved members individually. |

To use the low-level function, pass `ctmap.dynamic_tree_cut(linkage, distance_matrix, count_profiles)` with all arrays in the same leaf order. Use `final_labels` for the final partition. The initial `core_labels` can contain zeros. Keep the resulting partition separate from the fixed cuts when testing nestedness.
