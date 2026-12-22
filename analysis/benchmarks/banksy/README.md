# BANKSY

Use a separate BANKSY environment. The [CPU](../environments/banksy_cpu.txt) and [GPU](../environments/banksy_gpu.txt) snapshots describe separate installations. Run these commands from the repository root.

```bash
python analysis/benchmarks/banksy/run.py simulation --seed 153 --dry-run
python analysis/benchmarks/banksy/run.py simulation --seed 153
python analysis/benchmarks/banksy/run.py brain
```

The simulation command reads `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad`. Change `--seed` to choose another dataset. A seed specified in the input filename must match the requested seed. The brain command reads `data/brain.h5ad`. Supply the prepared section with the cells to be analyzed. BANKSY uses every input cell. Both files need unique observation names, expression in `X` and coordinates in `obsm["spatial"]`. Pass `--input PATH` to override the input location.

The [simulation grid](../simulation/banksy.yaml) has 20 Leiden resolutions from 0.05 through 1.00 and spatial weight 0.4. The [brain grid](../brain/banksy.yaml) combines 180 resolutions from 0.05 through 9.00 with weights 0.2, 0.4, 0.6, 0.8 and 1.0. Both use 0.05 increments. The runner removes invariant genes, standardizes expression and clips values to the range −10 to 10 before computing neighborhood features.

Each dataset has a directory in `results/benchmark/banksy/` with a summary, intermediate caches and per-fit labels in `runs/`. A completed run contains `labels.csv.gz`, `metadata.json` and `DONE`. The default resumes matching fits. Use a new `--output-root` for different inputs or a custom grid supplied with `--config`. Run only one writer per dataset and output directory.

Simulations optionally accept `--target-k 2 5`. This explores extra resolutions when the initial grid misses a domain count. It uses observed counts only and may go beyond the listed grid. This option is off by default. Use a separate output root for adaptive runs so later scoring excludes them from fixed-grid results.
