# CellCharter

Run from the repository root in a separate CellCharter environment with CUDA. The [environment snapshot](../environments/cellcharter.txt) records the versions used. A dry run needs Python and PyYAML only.

```bash
python analysis/benchmarks/cellcharter/run.py simulation --seed 153 --dry-run
python analysis/benchmarks/cellcharter/run.py simulation --seed 153
python analysis/benchmarks/cellcharter/run.py brain
```

The default inputs are `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad` and `data/brain.h5ad`. Change `--seed` for each simulation. To use another path, supply `--input` and keep the matching dataset seed. Each H5AD needs unique observation IDs, spatial coordinates in `obsm["spatial"]`, and raw counts in `layers["counts"]` or `X`, in that order of preference. Use the same cells as the reference annotations.

The runner retains genes with at least three counts in total, fits a ten-dimensional scVI representation and aggregates neighboring representations on a spatial graph. The [simulation configuration](../simulation/cellcharter.yaml) runs 2–5 clusters with three neighborhood layers. The [brain configuration](../brain/cellcharter.yaml) runs 2–115 clusters with one to four layers each. Both use model seed 0.

Results are stored under `results/benchmark/cellcharter/<dataset_id>/variants/<variant>/`. Each completed fit contains `labels.npz`, `metrics.json` and a `SUCCESS` marker. The [simulation scorer](../../metrics/simulation/README.md) reads these checkpoints directly. Rerunning resumes matching fits. For a separate experiment, use a new `--output-root` so the scorer only sees the intended fits. Use `--gpu` to restrict the visible CUDA device.
