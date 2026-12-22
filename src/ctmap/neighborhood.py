"""Cell-type counts from overlapping spatial neighborhoods."""

from numbers import Integral, Real
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def aligned_types(labels, table):
    types = pd.Series(labels)
    if len(types) != len(table) or types.isna().any():
        raise ValueError("Provide one nonmissing cell type per row")
    if isinstance(table, pd.DataFrame):
        if isinstance(labels, pd.Series) and not labels.index.equals(table.index):
            raise ValueError("Cell IDs and order must agree")
        types.index = table.index
    if not types.index.is_unique or types.index.hasnans:
        raise ValueError("Cell IDs must be unique and nonmissing")
    return types.astype("category")


def _inputs(coordinates, cell_types):
    coords = np.asarray(coordinates)
    if coords.ndim != 2 or not coords.shape[1] or len(coords) < 2:
        raise ValueError("Supply coordinates for at least two cells")
    if not np.issubdtype(coords.dtype, np.number):
        coords = np.asarray(coordinates, dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError("Coordinates must be finite")
    return coords, aligned_types(cell_types, coordinates)


def _limit(n, include_self):
    if not isinstance(include_self, (bool, np.bool_)):
        raise ValueError("include_self must be a boolean")
    return n if include_self else n - 1


def _neighbors(coords, f, include_self=False):
    """Place the anchor exactly once or omit it, even with tied coordinates."""
    size = min(f + 1, len(coords))
    distances, indices = NearestNeighbors(n_neighbors=size).fit(coords).kneighbors(coords)
    for i, row in enumerate(indices):
        keep = row != i
        other, dist = row[keep], distances[i, keep]
        if include_self:
            yield np.r_[i, other[: f - 1]], np.r_[0.0, dist[: f - 1]]
        else:
            yield other[:f], dist[:f]


def _fraction(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not 0 <= x <= 1:
        raise ValueError(f"{name} must be a fraction in [0, 1]")
    return float(x)


def suggest_neighbors(
    coordinates,
    cell_types,
    candidates=None,
    *,
    dominant_frac=0.9,
    min_types=2,
    max_pure_fraction=0.5,
    min_multi_fraction=0.7,
    n_max_fs=10,
    include_self=False,
):
    """Select the smallest passing neighborhood size, with diagnostics.

    A neighborhood is pure when its most abundant type reaches dominant_frac.
    A multitype neighborhood has at least min_types types with two or more
    cells each. If no size passes, choose the smallest maximizer of P_multi.
    The focal cell, if included, counts toward the requested total size.
    """
    coords, types = _inputs(coordinates, cell_types)
    n = len(coords)
    limit = _limit(n, include_self)
    dominant_frac = _fraction(dominant_frac, "dominant_frac")
    max_pure_fraction = _fraction(max_pure_fraction, "max_pure_fraction")
    min_multi_fraction = _fraction(min_multi_fraction, "min_multi_fraction")
    min_types = integer(min_types, "min_types")
    n_max_fs = integer(n_max_fs, "n_max_fs")
    if candidates is None:
        candidates = np.round(np.geomspace(5, min(limit, 500), n_max_fs)).astype(int)
    fs = sorted({min(integer(v, "candidate size"), limit) for v in candidates})
    if not fs:
        raise ValueError("Specify at least one neighborhood size")
    codes = types.cat.codes.to_numpy()
    m = len(types.cat.categories)
    pure = np.zeros(len(fs))
    multi = np.zeros(len(fs))
    radii = np.empty((n, len(fs)))
    for i, (indices, distances) in enumerate(_neighbors(coords, fs[-1], include_self)):
        ordered = codes[indices]
        for j, f in enumerate(fs):
            counts = np.bincount(ordered[:f], minlength=m)
            pure[j] += counts.max() / f >= dominant_frac
            multi[j] += (counts >= 2).sum() >= min_types
            radii[i, j] = distances[f - 1]
    summary = pd.DataFrame(
        dict(
            f=fs,
            P_pure=pure / n,
            P_multi=multi / n,
            median_radius=np.median(radii, axis=0),
            n_cells=n,
            include_self=bool(include_self),
        )
    )
    passing = summary[
        (summary.P_pure <= max_pure_fraction) & (summary.P_multi >= min_multi_fraction)
    ]
    selected = passing.f.iloc[0] if len(passing) else summary.f.iloc[multi.argmax()]
    return int(selected), summary


def suggest_f_values(
    df,
    cell_type_col,
    coords,
    candidate_fs=None,
    dominant_frac=0.9,
    min_types=2,
    max_pure_fraction=0.5,
    min_multi_fraction=0.7,
    n_max_fs=10,
    random_state=None,
    include_self=False,
):
    """Original table interface. Return None if none of the candidates pass.

    The deterministic search accepts random_state for source compatibility.
    """
    f, diag = suggest_neighbors(
        coords,
        df[cell_type_col],
        candidate_fs,
        dominant_frac=dominant_frac,
        min_types=min_types,
        max_pure_fraction=max_pure_fraction,
        min_multi_fraction=min_multi_fraction,
        n_max_fs=n_max_fs,
        include_self=include_self,
    )
    passed = (diag.P_pure <= max_pure_fraction) & (diag.P_multi >= min_multi_fraction)
    return (f if passed.any() else None), diag


def _counts(coordinates, cell_types, n_neighbors, include_self, *, save_neighbors=False):
    coords, types = _inputs(coordinates, cell_types)
    f = integer(n_neighbors, "n_neighbors")
    if f > _limit(len(coords), include_self):
        if include_self:
            raise ValueError("n_neighbors cannot exceed the number of cells")
        raise ValueError("n_neighbors must be smaller than the number of cells")
    codes = types.cat.codes.to_numpy()
    columns = types.cat.categories
    counts = np.empty((len(coords), len(columns)), dtype=np.int32)
    neighbors = np.empty((len(coords), f), dtype=np.int64) if save_neighbors else None
    radii = np.empty((len(coords), f)) if save_neighbors else None
    for i, (indices, distances) in enumerate(_neighbors(coords, f, include_self)):
        counts[i] = np.bincount(codes[indices], minlength=len(columns))
        if save_neighbors:
            neighbors[i], radii[i] = indices, distances
    frame = pd.DataFrame(counts, index=types.index, columns=columns)
    return frame, neighbors, radii


def neighborhood_counts(coordinates, cell_types, *, n_neighbors, include_self=False):
    """Return counts for one section. Each row sums to n_neighbors."""
    return _counts(coordinates, cell_types, n_neighbors, include_self)[0]


def cell_type_composition(
    adata,
    spatial_basis,
    label_name,
    k=40,
    include_self=False,
    store_neighbor_labels=True,
    dtype=np.int32,
):
    """Add counts, indices and distances to AnnData in place using the original keys."""
    labels = adata.obs[label_name]
    table, indices, distances = _counts(
        adata.obsm[spatial_basis], labels, k, include_self, save_neighbors=True
    )
    dtype = np.dtype(dtype)
    if dtype.kind not in "iuf" or (
        dtype.kind in "iu" and np.iinfo(dtype).max < table.to_numpy().max()
    ):
        raise ValueError("Choose a numeric dtype that can represent all counts")
    table = table.astype(dtype)
    table.columns = table.columns.astype(str)
    if not table.columns.is_unique:
        raise ValueError("Distinct cell types have identical string names")
    key = f"kNN_neighbor_{label_name}_frequency_{k}"
    adata.obsm[key] = table
    adata.uns[key + "_columns"] = table.columns.tolist()
    adata.uns[key + "_include_self"] = bool(include_self)
    adata.obsm[f"kNN_neighbor_index_{k}"] = indices
    adata.obsm[f"kNN_neighbor_distance_{k}"] = distances
    label_key = f"kNN_neighbor_{label_name}_{k}"
    if store_neighbor_labels:
        adata.obsm[label_key] = pd.DataFrame(
            labels.to_numpy()[indices],
            index=labels.index,
            columns=[f"neighbor_{i + 1}" for i in range(k)],
        )
    elif label_key in adata.obsm:
        del adata.obsm[label_key]
    return adata


def validate_knn_frequency_table(kNN_df, adata, label_name, strict_index=True):
    """Check that a saved count table has the expected type columns and cell order."""
    if not isinstance(kNN_df, pd.DataFrame):
        raise TypeError("kNN_df must be a pandas DataFrame")
    expected = adata.obs[label_name].astype("category").cat.categories.astype(str).tolist()
    if list(map(str, kNN_df.columns)) != expected:
        raise ValueError("Cached table columns must match the cell-type category order")
    if strict_index and not kNN_df.index.astype(str).equals(adata.obs.index.astype(str)):
        raise ValueError("Cached table index must match the AnnData cell IDs in order")
    return True
