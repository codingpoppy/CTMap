# Novae

Run from the repository root in a separate Novae environment with CUDA. The [environment snapshot](../environments/novae.txt) records the versions used. A dry run needs Python, NumPy, pandas and PyYAML. For inference, make the pretrained `MICS-Lab/novae-mouse-0` model available locally or allow the initial download.

```bash
python analysis/benchmarks/novae/run.py simulation --seed 153 --dry-run
python analysis/benchmarks/novae/run.py simulation --seed 153
python analysis/benchmarks/novae/run.py brain
```

The default inputs are `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad` and `data/brain.h5ad`. Change `--seed` for each simulation. To use another path, supply `--input` and keep the matching dataset seed. Each H5AD needs unique observation IDs, gene expression in `X` and coordinates in `obsm["spatial"]`. The brain file also carries the `supertype` annotation as metadata. Use the same cells as the reference annotations.

The model runs once per dataset with fixed model seed 0, without fine-tuning or additional expression normalization. All domain assignments come from the same prototype hierarchy. The [simulation configuration](../simulation/novae.yaml) requests 2–5 domains and the [brain configuration](../brain/novae.yaml) requests 2–120. Only represented prototypes contribute to the realized domain count. When fewer prototypes are represented, the runner reports the maximum available count.

The output directory is `results/benchmark/novae/<dataset_id>/`. Keep the cached hierarchy in `shared/` and the `k_<count>/` folders together for [simulation scoring](../../metrics/simulation/README.md). The summary table lists realized cuts. Rerunning reuses a matching inference. Choose a fresh `--output-root` for a different dataset or configuration. Use `--gpu` to restrict the visible CUDA device.
