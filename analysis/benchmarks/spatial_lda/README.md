# spatial-LDA

Run both steps from the repository root. The study used spatial-lda 0.1.3 with Python 3.7. The separate preparation step lets a current version of AnnData read each H5AD and export cell IDs, annotations and spatial coordinates for that older environment.

## 1. Prepare inputs

In the CTMap environment with the `h5ad` extra installed, run either or both commands.

```bash
python analysis/benchmarks/spatial_lda/prepare.py simulation --seed 153
python analysis/benchmarks/spatial_lda/prepare.py brain
```

The simulation command reads `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad` and uses `obs.cell_type` and `obs.region_name`. The brain command reads `data/brain.h5ad` and uses `obs.supertype`, `obs.parcellation_division` and `obs.parcellation_category`. Both use `obsm["spatial"]` and the observation index for cell IDs. The brain analysis excludes unassigned divisions and recodes fiber tracts and VS.

## 2. Fit the models

Switch to the Python 3.7 spatial-LDA environment. See the [package version snapshot](../environments/spatial_lda_gpu.txt). Use the same input and output paths in both environments.

```bash
python analysis/benchmarks/spatial_lda/run.py simulation --seed 153
python analysis/benchmarks/spatial_lda/run.py brain
```

Both scripts accept `--input PATH` to specify the source H5AD and `--output-root PATH` to change the benchmark root. Use a fresh root for a different input at the same seed. Append `--dry-run` to preview the plan without exporting or fitting. The dataset seed chooses the simulated tissue. The model seed is fixed at 0.

| Study | Topics | Difference penalties | Fits |
| --- | --- | --- | ---: |
| [Simulation](../simulation/spatial_lda.yaml) | 2–5 | 0.1 | 4 per dataset |
| [Brain](../brain/spatial_lda.yaml) | 2–120 | 0.1, 1, 10 | 357 |

The fitter counts cell types in fixed-radius neighborhoods including the focal cell. It estimates the radius by averaging the root-mean-square distance of nearest neighbors to their neighborhood centroid. Spatial regularization uses the minimum spanning tree of the Voronoi adjacency graph. Each cell receives its highest-weight topic.

## Outputs and scoring

The default output directory is `results/benchmark/spatial_lda/<dataset_id>/`. Each completed fit contains `labels.csv.gz`, `metrics.json`, topic weights, model settings and a completion marker. Rerunning the fitting command reuses completed fits with matching settings. Use `--max-concurrent-runs 1` to fit one model at a time.

For manuscript comparisons, use the scoring scripts in `analysis/metrics/`. The optional per-fit diagnostics in `metrics.json` compare assignments against a single reference column. The [simulation scorer](../../metrics/simulation/README.md) instead compares each partition to the corresponding reference at the realized number of occupied topics.
