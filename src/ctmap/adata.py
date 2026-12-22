"""Fit, annotate and export spatial AnnData without changing source labels."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse


def _ids(values):
    index = pd.Index(values)
    if index.hasnans:
        raise ValueError("Cell IDs must be complete")
    index = index.astype(str)
    if not index.is_unique or (index.str.strip() == "").any():
        raise ValueError("Cell IDs must be unique and nonempty")
    return index


def _table(frame):
    data = frame.copy()
    if "cell_id" in data:
        data = data.set_index("cell_id")
    data.index = _ids(data.index)
    return data


def _align(frame, ids):
    if len(frame) != len(ids) or not ids.isin(frame.index).all():
        raise ValueError("Cell ID sets must agree")
    return frame.loc[ids]


def fit_adata(
    adata, cell_type_key="cell_type", *, spatial_key="spatial", n_components, **options
):
    """Return a Result from one section, reading only coordinates and annotations.

    Extra options are passed to ctmap.fit. The input is left unchanged.
    """
    from .api import fit

    if cell_type_key not in adata.obs or spatial_key not in adata.obsm:
        raise KeyError(f"Expected obs[{cell_type_key!r}] and obsm[{spatial_key!r}]")
    ids = _ids(adata.obs_names)
    coords = adata.obsm[spatial_key]
    if isinstance(coords, pd.DataFrame) and not coords.index.equals(ids):
        raise ValueError("Coordinate rows must follow obs_names")
    return fit(
        pd.DataFrame(np.asarray(coords), index=ids),
        adata.obs[cell_type_key],
        n_components=n_components,
        **options,
    )


def make_ctmap_light_adata(obs, spatial=None, spatial_key="spatial", uns=None):
    """Build an AnnData with zero genes, optional coordinates and a copy of obs.

    DataFrames align by cell_id or index. Arrays must be in observation order.
    """
    try:
        from anndata import AnnData
    except ImportError as exc:
        raise ImportError("Install CTMap with the h5ad extra for AnnData support") from exc

    cells = _table(obs)
    obj = AnnData(sparse.csr_matrix((len(cells), 0), dtype=np.float32), obs=cells)
    if spatial is not None:
        if isinstance(spatial, pd.DataFrame):
            coords = _align(_table(spatial), cells.index)
            names = list(map(str, coords.columns))
            matrix = coords.to_numpy(dtype=float)
        else:
            matrix = np.array(spatial, dtype=float, copy=True)
            names = None
        if matrix.ndim != 2 or len(matrix) != len(cells) or matrix.shape[1] == 0:
            raise ValueError("Coordinates must have one row per cell and at least one column")
        if not np.isfinite(matrix).all():
            raise ValueError("Coordinates must be finite")
        if names is None:
            names = (
                ["x", "y"]
                if matrix.shape[1] == 2
                else [f"spatial_{i}" for i in range(matrix.shape[1])]
            )
        obj.obsm[spatial_key] = matrix
        obj.uns[f"{spatial_key}_columns"] = names
    if uns:
        obj.uns.update(deepcopy(dict(uns)))
    return obj


def annotate_adata(
    adata,
    result,
    *,
    cuts=(),
    spatial_key="spatial",
    light=False,
    prefix="CTMap",
    extra_labels=None,
):
    """Return a labeled copy with leaf IDs, selected fixed cuts and fit metadata.

    Use light=True to omit expression and keep only obs, coordinates and the
    CTMap summary. extra_labels accepts a cell-indexed Series or DataFrame for
    other partitions, such as an independently computed dynamic cut.
    """
    ids = _ids(adata.obs_names)
    if not isinstance(prefix, str) or not prefix or "/" in prefix:
        raise ValueError("Use a nonempty prefix without '/'")
    labels = result.leaf.to_frame(f"{prefix}_leaf")
    for k in cuts:
        labels[f"{prefix}_k{k}"] = result.cut(k)
    labels.index = _ids(labels.index)
    labels = _align(labels, ids)
    if extra_labels is not None:
        if isinstance(extra_labels, pd.Series):
            extra_labels = extra_labels.to_frame()
        if not isinstance(extra_labels, pd.DataFrame):
            raise TypeError("extra_labels must be an indexed Series or DataFrame")
        extra = _align(_table(extra_labels), ids)
        labels = pd.concat([labels, extra], axis=1, verify_integrity=True)
    if labels.isna().any().any():
        raise ValueError("Every cell must have a label for every requested partition")
    if any(not isinstance(c, str) or not c or "/" in c for c in labels.columns):
        raise ValueError("All added label columns need nonempty names without '/'")
    if prefix in adata.uns or labels.columns.intersection(adata.obs.columns).size:
        raise ValueError(
            "CTMap output already exists. Choose a different prefix or column name."
        )
    if light:
        # The AnnData index is authoritative even if an unrelated cell_id column exists.
        obs = adata.obs
        if "cell_id" in obs and not _ids(obs["cell_id"]).equals(ids):
            raise ValueError("cell_id differs from obs_names")
        out = make_ctmap_light_adata(obs, adata.obsm[spatial_key], spatial_key)
    else:
        out = adata.copy()
    out.obs = pd.concat([out.obs, labels], axis=1)
    summary = {
        "tree_linkage": result.linkage.copy(),
        "leaf_ids": result.leaf_counts.index.to_numpy(copy=True),
        "leaf_by_hierarchy_cell_type_counts": result.leaf_counts.to_numpy(copy=True),
        "leaf_cell_types": list(map(str, result.leaf_counts.columns)),
        "profiles": result.profiles.to_numpy(copy=True),
        "profile_cell_types": list(map(str, result.profiles.columns)),
        "regularization": result.regularization,
        "alpha": result.alpha,
        "include_self": result.include_self,
        "light_adata_x_empty": bool(light),
    }
    if result.distance_matrix is not None:
        summary["distance_matrix"] = result.distance_matrix.copy()
    for key in ("n_neighbors", "hill_floor", "entropy_floor"):
        value = getattr(result, key)
        if value is not None:
            summary[key] = value
    out.uns[prefix] = summary
    return out


def write_h5ad(adata, path):
    """Write to a new path. Publish the file only after serialization succeeds."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temporary = Path(folder) / "section.h5ad"
        adata.write_h5ad(temporary)
        # Linking fails if another process created the destination during the write.
        os.link(temporary, destination)
    return destination


def _read_cells(path):
    names = pd.read_csv(path, nrows=0).columns
    key = "cell_id" if "cell_id" in names else names[0]
    data = pd.read_csv(path, dtype={key: str}, keep_default_na=False)
    return data.rename(columns={key: "cell_id"})


def make_ctmap_light_adata_from_outputs(
    obs_labels_csv,
    spatial_coordinates_csv,
    output_h5ad=None,
    spatial_key="spatial",
    uns=None,
    config_yaml=None,
    tree_linkage_csv=None,
    cluster_counts_csv=None,
):
    """Reconstruct a lightweight AnnData from wide labels and spatial tables.

    Both tables need cell_id or an exported index in the first column. The
    optional linkage CSV supports both headerless and labeled four-column files.
    """
    metadata = deepcopy(dict(uns or {}))
    info = metadata.setdefault("CTMap", {})
    info.update(
        obs_labels_csv=str(obs_labels_csv),
        spatial_coordinates_csv=str(spatial_coordinates_csv),
        light_adata_x_empty=True,
    )
    if config_yaml is not None:
        import yaml

        info["config"] = yaml.safe_load(Path(config_yaml).read_text())
    if tree_linkage_csv is not None:
        rows = pd.read_csv(tree_linkage_csv, header=None)
        if rows.shape[1] != 4:
            raise ValueError("Expected a four-column linkage CSV")
        if rows.iloc[0].astype(str).str.lower().tolist() == [
            "left",
            "right",
            "height",
            "leaves",
        ]:
            rows = rows.iloc[1:]
        info["tree_linkage"] = rows.to_numpy(dtype=float)
        info["tree_linkage_csv"] = str(tree_linkage_csv)
    if cluster_counts_csv is not None:
        info["leaf_by_hierarchy_cell_type_counts"] = pd.read_csv(
            cluster_counts_csv, index_col=0
        )
        info["cluster_counts_csv"] = str(cluster_counts_csv)
    out = make_ctmap_light_adata(
        _read_cells(obs_labels_csv),
        _read_cells(spatial_coordinates_csv),
        spatial_key,
        metadata,
    )
    if output_h5ad is not None:
        write_h5ad(out, output_h5ad)
    return out
