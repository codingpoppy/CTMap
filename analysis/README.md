# Study workflow

Run all commands from the repository root. Use the CTMap environment for fitting and scoring. Install the study extras with `python -m pip install ".[demo,h5ad,dynamic,test]"`. The [comparison methods](benchmarks/README.md) and [scDesign3 simulator](simulation/README.md) run in separate environments.

## Start with the supplied simulation

The H5AD contains 5,000 simulated cells and 1,815 genes. Its coordinates and cell types match the [CSV tutorial](../examples/tutorial.py). The H5AD retains the original region names with “sleeve” in place of “zone”. The partitions are identical up to label names.

```bash
dataset=sim_hierarchical_sc3_new_v2_2.0_seed_153
python analysis/study.py simulation "data/simulation/$dataset.h5ad" "results/simulation/$dataset"
python analysis/metrics/simulation/generate_sim_ground_truth.py \
  --data-dir data/simulation --truth-root results/truth
python analysis/metrics/simulation/compute_sim_benchmark_metrics.py \
  --truth-root results/truth --ctmap-root results/simulation \
  --methods ctmap --ks 2 3 4 5 --output-dir results/metrics
```

Inspect `results/metrics/run_metrics.csv` for AMI and V-measure at each domain count. In `hierarchy_metrics.csv`, this example has a complete one-to-one match and a rooted Robinson–Foulds distance of zero. See the [simulation scoring guide](metrics/simulation/README.md) to include the five comparison methods. Use fresh output paths for new analyses.

## Run CTMap on a tissue section

Supply annotated H5AD files for the individual sections. The repository includes simulated data only. Keep each section in its own file and use unique observation IDs.

| Study | Cell-type column in `obs` | Coordinates in `obsm` | Initial components |
| --- | --- | --- | ---: |
| Simulation | `cell_type` | `spatial` | 5 |
| Mouse ileum, ile1 | `cell_type` | `spatial_yflipped` | 25 |
| Mouse brain, Zhuang-ABCA-3.010 | `supertype` | `spatial` | 120 |

### Mouse ileum

```bash
python analysis/study.py ileum data/ileum.h5ad results/ileum --clean 25
```

Use the fine cell-type annotations for CTMap. The mapping to broad classes in the [simulation guide](simulation/README.md) is used for expression simulation.

### Mouse brain

Start with an annotated section containing `supertype`, `parcellation_category` and `parcellation_division`. The preparation command keeps cells with annotated supertypes and finite coordinates, removes divisions marked unassigned and harmonizes the division labels for fiber tracts and VS. It preserves any supplied finer annotations. All methods should use the resulting file so their cell IDs agree. If the input is already prepared, use it directly as `data/brain.h5ad`.

```bash
python analysis/prepare_brain.py data/brain_source.h5ad
python analysis/study.py brain data/brain.h5ad results/brain120
python analysis/metrics/real_data/score_brain.py --methods ctmap
```

See [brain scoring](metrics/real_data/README.md) to use additional reference columns and include comparison methods.

## Inspect a fit

The study runner saves cell assignments in `domains.csv`, the merge sequence in `tree.csv`, pooled counts in `leaf_counts.csv` and pairwise distances in `leaf_distances.csv`. It also writes the fitted neighborhood profiles, a hierarchy check and a record of the fit in `settings.json`. Neighborhood size is selected automatically unless `--neighbors` is supplied.

- `--clean` takes one or more domain counts. It adds cleaned assignments in separate columns. Use the raw assignments to retain the nested hierarchy.
- `--light-h5ad` saves an annotated H5AD without the expression matrix.
- The study uses a Hill diversity penalty with a threshold of 1.5. See the [package guide](../README.md) for other regularization options.
- Use [post hoc cutting](../docs/dynamic.md) to examine a completed dendrogram separately. Each `k` column in the standard fit comes from reversing the merge sequence.

## Scope of this release

The manuscript brain analysis used dynamic cuts for up to 29 domains and ordinary reverse merges above that range. This release provides the general dynamic cutting function and ordinary partitions. It omits the study-specific dynamic cut sweep and the construction of the fine brain reference. The scoring scripts retain individual runs. Final run selection, bootstrap summaries and figure generation are outside this release.
