# CTMap

CTMap identifies spatial domains from the cell types around each cell and organizes the domains into a hierarchy. Fit a section once, then choose how many domains to display by cutting the tree.

![Four nested cuts of one fitted tree in the 5,000-cell simulation](examples/expected.png)

## Run the example

Run these commands from the repository root. The tutorial uses CPU JAX and a bundled 5,000-cell simulation. It requires no tissue downloads, R installation or comparison methods.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[demo,test]"
python examples/tutorial.py
python -m pytest -q
```

Open `demo_output/domains.png` to see the same section at four resolutions. The tutorial also writes a table of cell assignments, the cell-type counts in each leaf, neighborhood diagnostics and agreement with the simulation design. For a second run, use a new path such as `python examples/tutorial.py --out results/second`.

The example is a CSV export of simulation seed 153 with 5,000 cells. The model seed is 12345. The CSV includes the cell coordinates, type labels and reference partitions. Gene expression is unnecessary for this example. The reference columns are used only for scoring. The [study guide](analysis/README.md) uses the same cells in H5AD format, including simulated expression for the comparison methods.

On the tested CPU environment the model selected eight neighbors, calibrated the penalty coefficient to 75.6137 and produced five occupied domains. Inspect `demo_output/agreement.csv` for the scores on this single example.

| Domains | AMI | V-measure |
| ---: | ---: | ---: |
| 2 | 0.9294 | 0.9295 |
| 3 | 0.8865 | 0.8866 |
| 4 | 0.8749 | 0.8750 |
| 5 | 0.8467 | 0.8469 |

The reference environment used Python 3.9.6 on Apple silicon with CPU JAX. To request the same dependency versions on a compatible platform, add `-c constraints-demo.txt` to the package installation command. Numerical results can vary with the backend, dependency versions and tied spatial distances.

## Guides

| Task | Guide |
| --- | --- |
| Choose K, inspect uncertain assignments or compare component profiles | [Selection and diagnostics](docs/selection.md) |
| Add labels to AnnData, write H5AD or plot a spatial map | [AnnData and plotting](docs/anndata.md) |
| Apply dynamic tree cutting to a saved dendrogram | [Post hoc dynamic cutting](docs/dynamic.md) |
| Match to ground truth or measure spatial continuity, fragmentation and hierarchy agreement | [Evaluation](docs/metrics.md) |
| Run CTMap on the supplied H5AD, mouse ileum or mouse brain | [Study workflow](analysis/README.md) |
| Generate simulated tissues with expression | [Simulation](analysis/simulation/README.md) |
| Run the five comparison methods | [Benchmarks](analysis/benchmarks/README.md) |
| Evaluate partitions against supplied anatomical annotations | [Brain scoring](analysis/metrics/real_data/README.md) |
| Score saved simulation fits and check rooted Robinson–Foulds distance | [Simulation benchmarks](analysis/metrics/simulation/README.md) |

For all optional features and tests, run `python -m pip install ".[demo,h5ad,dynamic,test]"`. The core package can be installed by itself with `python -m pip install .`.

## Fit your own section

Provide one row per cell with a unique identifier, coordinates measured on a common scale and a cell-type label. Analyze sections separately so that neighbors come from the same tissue. Choose an initial number of mixture components for the finest resolution you want to investigate. Five is specific to this simulation.

```python
import pandas as pd
import ctmap

cells = pd.read_csv("examples/seed_153.csv", index_col="cell_id",
                    float_precision="round_trip")
xy = cells[["x", "y"]]
types = cells["cell_type"]
result = ctmap.fit(xy, types, n_components=5)

print(result.n_neighbors)
print(result.selection)
print(result.leaf_counts)
cells["compartment"] = result.cut(3)
cells["domain"] = result.cut(5)
```

CTMap counts the types of the nearest other cells. By default it chooses the smallest candidate neighborhood in which at least 70% of neighborhoods contain two or more types represented by at least two cells each, and at most 50% contain at least 90% of a single type. If no candidate passes, it maximizes the first fraction and breaks ties in favor of the smaller neighborhood. To use a fixed size, pass `n_neighbors` to `fit`.

### Customize the neighborhood

By default, the focal cell is excluded. With `include_self=True`, the focal cell occupies exactly one of the requested positions, including for coincident coordinates. For a fixed size of eight, this means one focal cell and seven others.

```python
options = dict(candidates=[5, 8, 14, 23], dominant_frac=0.90,
               min_types=2, max_pure_fraction=0.50, min_multi_fraction=0.70)
f, diagnostics = ctmap.suggest_neighbors(xy, types, **options)
print(f, diagnostics)
custom = ctmap.fit(xy, types, n_components=5, neighborhood_options=options)
```

The candidate size is the total number of cells contributing to each count vector. `dominant_frac` sets the cutoff for a single dominant type. `min_types` sets the number of types that must each occur at least twice. The two fraction thresholds apply across neighborhoods. Use `n_max_fs` to change the number of automatically generated sizes. To bypass the search, supply `n_neighbors` alone.

### Start from neighborhood counts

```python
counts = ctmap.neighborhood_counts(xy, types, n_neighbors=8)
result = ctmap.fit_counts(counts, types, n_components=5)
```

The mixture takes nonnegative integer counts with positive row totals. Rows correspond to focal cells and columns to cell types. Keep cell identifiers and row order identical across inputs. The hierarchy uses the focal cell labels to count each assigned cell once. It repeatedly merges the two domains with the smallest Jensen–Shannon divergence between their empirical cell-type distributions.

### Choose a regularizer

Both `fit` and `fit_counts` accept the same `regularization` option. The study default is `"hill_floor"`. The other modes are available for users who want to change how the fitted cell-type profiles are regularized.

| Value | Effect | Threshold |
| --- | --- | --- |
| `"hill_floor"` | Penalizes the squared shortfall of the inverse Simpson index below a specified effective number of types. | `hill_floor=1.5` |
| `"entropy"` | Rewards higher Shannon entropy across the full range of compositions. | None |
| `"entropy_floor"` | Penalizes the squared shortfall of normalized Shannon entropy below the chosen threshold. | `entropy_floor=0.30` |
| `"none"` | Fits the unregularized mixture and skips the pilot. | None |

```python
reward = ctmap.fit(xy, types, n_components=5, regularization="entropy")
thresholded = ctmap.fit_counts(
    counts, types, n_components=5, regularization="entropy_floor", entropy_floor=0.30
)
```

Shannon entropy is computed with natural logarithms. The floor divides it by the log of the number of cell-type columns, giving a scale from 0 to 1. For a single type, the normalized entropy is zero. The Hill floor is measured in effective types. A threshold of 0.30 on one scale has no fixed equivalent on the other.

With either entropy option, the same unpenalized pilot and component weighting used by the default fit apply. Pass a nonnegative `alpha` to skip the pilot and set the strength directly. Equal values of `alpha` can have different effects across these objectives. The Python API also accepts `"shannon"`, `"shannon_floor"` and `"simpson_floor"` as aliases and `None` for no regularization.

### Read the results

- `result.profiles` gives the fitted neighborhood probabilities for retained components. `result.memberships` stores the last E-step weights for those components. Pruning can leave row sums below one.
- `result.leaf` gives zero-based maximum-weight component IDs. Only occupied leaves enter `result.leaf_counts`. Its row order defines leaf indices in `result.linkage`.
- `result.cut(k)` returns a named series of one-based domain labels for any integer from one to the number of occupied leaves. A label identifies a group within a tree. Match cells by ID when comparing fits.
- `result.dynamic_cut()` returns a separate post hoc partition. Its number of groups depends on the dendrogram and the cutting parameters. Install the `dynamic` extra first.
- `result.regularization` gives the canonical name. The active threshold is in `result.hill_floor` or `result.entropy_floor`. Unused thresholds are `None`.
- `result.alpha` is the coefficient used in the fit. `result.log_likelihood` tracks the unpenalized log-likelihood up to data-dependent constants.

## Study analyses

The [analysis directory](analysis/README.md) separates the manuscript workflows from the Python package. The default tutorial uses only coordinates and cell-type annotations. Each comparison method has a separate environment and a study-specific configuration. The study guide lists the required inputs and the analyses covered by this release.
