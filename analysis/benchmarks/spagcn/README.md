# spaGCN

Use a separate spaGCN environment. The [CPU](../environments/spagcn_cpu.txt) and [GPU](../environments/spagcn_gpu.txt) snapshots describe separate installations. Run these commands from the repository root.

```bash
python analysis/benchmarks/spagcn/run.py simulation --seed 153 --dry-run
python analysis/benchmarks/spagcn/run.py simulation --seed 153
python analysis/benchmarks/spagcn/run.py brain
```

The simulation command reads `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad`. Change `--seed` to choose another dataset. A seed specified in the input filename must match the requested seed. The brain command reads `data/brain.h5ad`. Pass `--input PATH` to override the input location. Both files need unique observation names, expression in `X` and coordinates in `obsm["spatial"]`. The brain analysis also reads `parcellation_division` and `parcellation_category` in `obs` to exclude unassigned divisions and to report division scores with fiber tracts and VS recoded.

The runner filters genes, normalizes counts per cell and log-transforms expression. It constructs a distance matrix from coordinates alone. Memory for this dense matrix grows quadratically with cell count. Louvain initialization uses resolutions from 0.05 through 1.00 for the [simulations](../simulation/spagcn.yaml) and from 0.05 through 9.00 for the [brain](../brain/spagcn.yaml), in increments of 0.05.

Find per-fit `labels.csv.gz` and `metrics.json` under `results/benchmark/spagcn/<dataset_id>/p_*/resolution_*/seed_*/`. Previously completed fits can be reused. Choose a new `--output-root` whenever changing the input or passing a custom YAML with `--config`. Run only one writer per dataset and output directory.

Simulations optionally accept `--target-k 2 5`. This explores extra resolutions when the initial grid misses a domain count. It uses observed counts only and may go beyond the listed grid. This option is off by default. Use a separate output root for adaptive runs so later scoring excludes them from fixed-grid results.
