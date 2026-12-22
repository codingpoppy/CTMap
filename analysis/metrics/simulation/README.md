# Score simulated tissues

Run these commands from the repository root with CTMap installed. Each partition is compared with the reference at its observed number of domains. Each fitted CTMap or Novae tree is evaluated once, separately from those comparisons.

## Try the 5,000-cell example

Run `python examples/tutorial.py` once with the `demo` extra installed. If you already have `demo_output/`, use it directly.

```bash
python analysis/metrics/simulation/compute_sim_benchmark_metrics.py \
  --ctmap-fit demo_output --reference-csv examples/seed_153.csv \
  --ks 2 3 4 5 --output-dir results/metrics_153
```

For this example, expect four partitions, AMI about 0.847 at five domains, and a rooted Robinson–Foulds (RF) distance of zero. The tree can recover the correct relationships even when some cells are assigned to different regions.

The same command accepts the output of `analysis/study.py simulation` or one original CTMap run directory. For the current CSV layout, keep `domains.csv`, `leaf_counts.csv` and `tree.csv` together. The reference CSV needs `cell_id` and `GT_k2` through `GT_k5`. A gzip-compressed CSV also works. The default checks require unique cell IDs, identical sets of cells and complete assignments.

## Score a batch

The examples below use the study's default filename prefix, `sim_hierarchical_sc3_new_v2_2.0`. To change it, pass the same `--dataset PREFIX` to both commands. Each dataset ID is `PREFIX_seed_N`, with N the simulation seed. Optional `--start-seed` and `--end-seed` bounds are inclusive.

1. **Export references** from simulation H5AD files named `PREFIX_seed_N.h5ad` in `data/simulation/`. Install H5AD support with `python -m pip install ".[h5ad]"`. The design fields are described in the [study workflow](../../README.md). Skip this step if the compressed reference files already exist.

```bash
python analysis/metrics/simulation/generate_sim_ground_truth.py \
  --data-dir data/simulation --truth-root results/truth
```

This creates `results/truth/<dataset_id>/ground_truth.csv.gz` for each seed. The exporter reads the design from the input, leaves the H5AD unchanged and refuses to overwrite a reference CSV.

2. **Score completed fits** from the CTMap environment. Place each CTMap fit in `results/simulation/<dataset_id>/`. For the original CTMap batch layout, the reader also discovers run directories underneath that path. Store competitor exports under `results/benchmark/<method>/<dataset_id>/`. Use a new output directory to preserve older reports.

```bash
python analysis/metrics/simulation/compute_sim_benchmark_metrics.py \
  --truth-root results/truth --ctmap-root results/simulation \
  --benchmark-root results/benchmark --output-dir results/metrics \
  --methods ctmap novae banksy cellcharter spagcn spatial_lda --ks 2 3 4 5
```

List only methods with available results. The [comparison runners](../../benchmarks/README.md) write the expected directory structure for the included seed 153 and additional simulations. Use `--method-dir 'novae=path/to/novae/{dataset_id}'` to point to another output location. Use only trusted original CTMap runs, as older exports may require loading a pickled result.

## Read the reports

| File | Contents |
| --- | --- |
| `run_metrics.csv` | Each eligible partition with AMI, ARI, homogeneity, completeness and V-measure at its realized domain count |
| `hierarchy_metrics.csv` | One row per CTMap or Novae tree with matching status, RF, scaled RF and exact recovery |
| `coverage.csv` | Number of scored partitions by dataset, method and requested domain count |
| `issues.csv` | Missing outputs, invalid partitions, alignment errors or unavailable trees |

The scorer retains all eligible candidates. Keep the tree evaluation separate. Check coverage and issues before summarizing replicates. Rerunning the scorer in the same directory replaces the four reports and reuses cached partition scores.

## How tree recovery is scored

[The tree reader](tree_method_readers.py) reads the CTMap leaf assignments and saved linkage, or nested Novae cuts from the same inference. [The flat reader](flat_method_readers.py) reads completed BANKSY, CellCharter, spaGCN and spatial-LDA runs.

[The hierarchy scorer](hierarchy_recovery_batch.py) matches the inferred leaves to the five simulated regions one-to-one. The assignment maximizes total cell-level Jaccard overlap, with scores below 0.05 set to −1. Every assigned pair must reach 0.05. The rooted RF distance counts nontrivial clades found in just one of the two trees.

- `scored` with `matched=1` indicates a complete assignment and RF of zero.
- `scored` with `matched=0` indicates a complete assignment and positive RF.
- `unmatched_leaves` counts as failed recovery with undefined RF.
- `unavailable` indicates a missing or invalid tree. Review the diagnostic before counting cases.
