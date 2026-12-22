# Work with AnnData and inspect domain maps

Install the optional packages from the repository root with `python -m pip install ".[h5ad,demo]"`. The examples below use the simulated section in this repository. Run them from the root so the paths resolve.

## Fit an annotated section

For a section already loaded into AnnData, start at `ctmap.fit_adata`. Specify the cell-type column in `obs` and the coordinate key in `obsm`. Each section must have unique cell IDs and complete annotations. Fit sections separately.

```python
import ctmap
import pandas as pd

cells = pd.read_csv("examples/seed_153.csv", index_col="cell_id",
                    float_precision="round_trip")
section = ctmap.make_ctmap_light_adata(
    cells[["cell_type"]], cells[["x", "y"]]
)
result = ctmap.fit_adata(
    section, cell_type_key="cell_type", spatial_key="spatial", n_components=5
)
```

The fit leaves the input unchanged and reads only coordinates and annotations. `fit_adata` accepts the same fitting options as `fit`. Use `spatial_key` consistently when a section uses a different coordinate key.

## Export the labels

```python
labeled = ctmap.annotate_adata(section, result, cuts=[2, 3, 4, 5])
ctmap.write_h5ad(labeled, "results/seed153_labeled.h5ad")
```

The default output is a copy that retains the source matrix, layers and metadata. For a large tissue, use `light=True` to create a smaller object with zero genes, the observation table, the chosen coordinates and the CTMap summary. The example input above already has zero genes. Every write requires a new file path.

- `obs["CTMap_leaf"]` identifies the fitted mixture component. `obs["CTMap_k3"]` gives the three-domain cut. The two numbering systems are independent.
- `uns["CTMap"]` stores the linkage, leaf IDs in tree order, empirical counts, fitted profiles, cell-type names, available distances and model settings. To add a second fit, pass another `prefix` to `annotate_adata`.
- Indexed labels are aligned by cell ID. Unmatched IDs, duplicate columns or existing CTMap output keys raise errors.

### Optional dynamic partition

Install the `dynamic` extra with `python -m pip install ".[dynamic]"` to apply a [post hoc dynamic cut](dynamic.md). The algorithm determines the number of domains. Preserve its labels as a separate named column.

```python
dynamic = result.dynamic_cut()
with_dynamic = ctmap.annotate_adata(
    section, result, cuts=[3, 5], extra_labels=dynamic, light=True
)
print(dynamic.name, dynamic.nunique())
```

To rebuild a lightweight object from tables, pass wide domain labels and coordinates to `ctmap.make_ctmap_light_adata_from_outputs("domains.csv", "coordinates.csv")`. Supply the same cell IDs in a `cell_id` column or in the first exported index column of each table. Array coordinates passed directly to `make_ctmap_light_adata` must follow observation order.

## Inspect the maps

```python
fig, axes = ctmap.spatial_plot(
    labeled, basis="spatial", color=["CTMap_k5", "CTMap_k3"],
    title=["Five domains", "Three domains"], invert_y=True,
    legend_position="bottom", hide_ticks=True, hide_spines=True,
    hide_axis_labels=True, size=2
)
```

The plot preserves coordinate aspect and uses the supplied orientation unless `invert_y=True`. The example flips the vertical axis to match the simulation diagram. For a DataFrame, supply x and y columns or pass their names as a pair with `basis=("x", "y")`. An indexed Series from any cut can also be plotted directly.

```python
fig, ax = ctmap.spatial_plot(
    cells, color=result.cut(3), highlight=[2],
    group_colors={1: "#B84952", 2: "#326B98", 3: "#428B65"},
    invert_y=True, title="Domain 2", size=2
)
```

Use `show=True` to display an interactive figure or `fig.savefig` to save one. Integer domain IDs are categorical. Continuous floating-point annotations receive a color bar. Specify `continuous=False` for floating-point group codes. For many domains, use `show_legend=False` or focus on selected groups. The `highlight` option changes only the plot. To create a persistent highlighted column on a labeled copy, use `ctmap.add_highlight_column(labeled, "CTMap_k3", [2])`.


## Store neighborhood information in an existing object

`ctmap.cell_type_composition` provides the earlier AnnData interface. It adds fields in place, so use a copy if you want to retain an untouched object.

```python
cached = section.copy()
ctmap.cell_type_composition(cached, "spatial", "cell_type", k=8,
                            include_self=False, store_neighbor_labels=True)
counts = cached.obsm["kNN_neighbor_cell_type_frequency_8"]
ctmap.validate_knn_frequency_table(counts, cached, "cell_type")
```

The neighbor indices and distances are stored in `obsm["kNN_neighbor_index_8"]` and `obsm["kNN_neighbor_distance_8"]`. The validator checks the type columns and cell order. Recompute the counts if coordinates or labels have changed.
