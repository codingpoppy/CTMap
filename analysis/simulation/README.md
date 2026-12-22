# Simulate a tissue section

A [complete example](../../data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad) is included for seed 153. Run [CTMap and the benchmark methods](../README.md) directly on this file without installing R. The commands below generate new sections. Run them from the repository root.

## Spatial data alone

In the CTMap environment, generate the spatial CSV for the tutorial. For a spatial H5AD, install the `h5ad` extra.

```bash
python analysis/simulation/generate.py --seed 153 --output results/regenerated_153.csv
python analysis/simulation/generate_h5ad.py --seed 153 --spatial-only
```

The spatial H5AD is written to `data/spatial/`. It has coordinates, cell types and design metadata. It can be used with CTMap. Expression-based methods require the complete H5AD described below.

## Spatial data with gene expression

Use a separate Python environment with working R and scDesign3 installations. The reference simulation used Python 3.10, R 4.4.3, R package scDesign3 1.4.0, scDesign3Py 1.0.0 and rpy2 3.5.17. The [Python requirements](requirements-expression.txt) are separate from CTMap. Ensure that the active R installation and its library are visible to rpy2.

```bash
Rscript -e 'print(packageVersion("scDesign3"))'
python -m pip install -r analysis/simulation/requirements-expression.txt
python analysis/simulation/generate_h5ad.py --seed 154 --reference data/ileum.h5ad
```

Provide the ile1 mouse ileum section with nonnegative, unlogged expression in `X` and the original `cell_type` and `layer` columns in `obs`. The generator excludes GALT and uses the [76-label mapping](ileum_cell_types.csv) to assign broad classes. Use `--mapping` for a different two-column CSV with the same class vocabulary. The script checks all retained labels.

Each invocation fits scDesign3 separately for each represented class using negative-binomial marginals and a Gaussian copula. The reference pseudocount total is 10,000. The simulator scales the fitted dispersion by 2 and retains native sampled counts, so individual simulated library sizes vary. The output records the model parameters and random seeds in `uns["simulation"]`.

The example command creates `data/simulation/sim_hierarchical_sc3_new_v2_2.0_seed_154.h5ad`. Change the seed for each replicate. Use `--output` to choose a new destination when regenerating seed 153. The script refuses to overwrite an existing file.

## Design and validation

Every dataset contains 5,000 cells. The core, upper zone, middle zone, lower zone and outer layer contain 500, 260, 885, 2,295 and 1,060 cells, respectively. The spatial and expression generators use separate random streams. The original class order is retained, including two classes with zero sampling probability.

| Simulated label | Reference class |
| --- | --- |
| A | Stromal/Mesenchymal |
| B | Endothelial/Vascular |
| C | Immune-Lymphoid |
| D | Epithelial |
| E | Immune-Myeloid |

The CSV contains `GT_k2` through `GT_k5` for scoring. The [reference exporter](../metrics/simulation/generate_sim_ground_truth.py) obtains the same partitions from the expected counts in an H5AD. The middle and lower zones merge first, followed by the upper zone, the core and finally the outer layer.

To verify the spatial draws and the inputs to scDesign3 against the bundled example, run `python -m pytest -q tests/test_analysis_workflows.py` in the CTMap environment with the test and H5AD extras. The tests check the class assignments and seed streams without fitting the R model.
