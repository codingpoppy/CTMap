"""Match partitions and evaluate spatial continuity and hierarchical agreement.

All vectors and adjacency matrices use a shared cell order. Supply hierarchy
columns from the finest to the coarsest partition.
"""

from __future__ import annotations

from itertools import combinations
from math import fsum, nan
from numbers import Integral
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    f1_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)
from sklearn.neighbors import NearestNeighbors

MixedPolicy = Literal["ignore", "violation", "as_coarsest"]
MergeWeightBy = Literal["event", "parent_size"]


def build_spatial_knn_graph(
    coords,
    n_neighbors: int = 8,
    symmetric: bool = True,
    include_self: bool = False,
) -> sparse.csr_matrix:
    """
    Build a sparse kNN graph from spatial coordinates.

    Parameters
    ----------
    coords:
        Array of shape (n_cells, 2) or (n_cells, d).
    n_neighbors:
        Number of nearest neighbors, excluding self by default.
    symmetric:
        If True, symmetrize the graph.
    include_self:
        If True, include self-neighbor edges. Usually False.

    Returns
    -------
    neighbors:
        Sparse CSR adjacency matrix with binary edges.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or not all(coords.shape) or not np.isfinite(coords).all():
        raise ValueError("coords must be a nonempty matrix with finite entries.")
    if (
        isinstance(n_neighbors, (bool, np.bool_))
        or not isinstance(n_neighbors, Integral)
        or n_neighbors < 1
    ):
        raise ValueError("n_neighbors must be a positive integer.")

    n = len(coords)
    # Count the focal cell once toward the requested size when it is included.
    k = min(n - 1, int(n_neighbors) - int(include_self))
    indices = (
        NearestNeighbors(n_neighbors=k + 1)
        .fit(coords)
        .kneighbors(coords, return_distance=False)
    )
    rows = np.repeat(np.arange(n), k)
    cols = np.empty((n, k), dtype=np.intp)
    for i, row in enumerate(indices):
        cols[i] = row[row != i][:k]
    graph = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols.ravel())), shape=(n, n)
    )
    if include_self:
        graph.setdiag(1)
    if symmetric:
        graph = graph.maximum(graph.T)
    return graph.tocsr()


def _edge_index_from_neighbors(neighbors):
    """Return each undirected, non-self neighbor pair once.

    Nonzero entries define edges regardless of their weights. Either
    direction establishes an edge in the resulting symmetric graph.
    """
    graph = sparse.csr_matrix(neighbors, copy=True)

    if graph.shape[0] != graph.shape[1]:
        raise ValueError("neighbors must be a square adjacency matrix.")

    graph.sum_duplicates()

    if not np.isfinite(graph.data).all():
        raise ValueError("neighbors must contain only finite values.")

    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1
    graph = graph.maximum(graph.T)

    edges = sparse.triu(graph, k=1, format="coo")
    return edges.row, edges.col


def spatial_edge_continuity(labels, neighbors) -> Dict[str, float]:
    """
    Summarize undirected non-self edges, excluding edges touching missing labels.

    same_edge_fraction = fraction of graph edges connecting same-label cells.
    boundary_edge_fraction = fraction of graph edges connecting different-label cells.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or np.shape(neighbors) != (len(labels), len(labels)):
        raise ValueError("Provide one label per row of a square adjacency matrix.")
    labels, _ = pd.factorize(labels, sort=False)
    row, col = _edge_index_from_neighbors(neighbors)

    valid = (labels[row] >= 0) & (labels[col] >= 0)
    row, col = row[valid], col[valid]
    if len(row) == 0:
        return {
            "same_edge_fraction": np.nan,
            "boundary_edge_fraction": np.nan,
            "n_edges": 0,
            "n_boundary_edges": 0,
            "n_same_edges": 0,
        }

    same = labels[row] == labels[col]
    n_edges = int(len(row))
    n_same = int(same.sum())
    n_boundary = n_edges - n_same

    return {
        "same_edge_fraction": float(n_same / n_edges),
        "boundary_edge_fraction": float(n_boundary / n_edges),
        "n_edges": n_edges,
        "n_boundary_edges": n_boundary,
        "n_same_edges": n_same,
    }


def local_edge_agreement_gain(labels, component_idx, target_label, neighbors):
    """Measure how relabeling one component would change agreement on incident edges.

    Count each undirected edge once and ignore self edges. The input labels and
    neighbor graph are left unchanged.
    """
    labels = np.asarray(labels)
    idx = np.asarray(component_idx)
    if labels.ndim != 1 or pd.isna(labels).any() or pd.isna(target_label):
        raise ValueError("Use one nonmissing label per cell and a nonmissing target")
    if idx.ndim != 1 or (
        idx.size and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(labels))
    ):
        raise ValueError("Use valid cell indices for the component")
    graph = sparse.csr_matrix(neighbors)
    if graph.shape != (len(labels), len(labels)):
        raise ValueError("The graph must be square and aligned to labels")
    idx = np.unique(idx.astype(np.intp))
    # Inspect only incident rows and columns, including either direction of an edge.
    local = graph[idx, :].astype(bool).maximum(graph[:, idx].T.astype(bool))
    i, j = local.nonzero()
    i = idx[i]
    member = np.zeros(len(labels), dtype=bool)
    member[idx] = True
    valid = (~member[j]) | (i < j)
    i, j = i[valid], j[valid]
    original = labels.astype(str)
    before = int(np.count_nonzero(original[i] == original[j]))
    after = int(np.count_nonzero(member[j] | (str(target_label) == original[j])))
    delta = after - before
    return {
        "delta_same_edges": delta,
        "delta_same_edge_fraction": delta / len(i) if len(i) else 0.0,
        "n_incident_edges": len(i),
        "same_before": before,
        "same_after": after,
    }


def fide_score(labels, neighbors, n_classes: int | None = None) -> float:
    """Unsupervised F1-score of intra-domain edges (FIDE).

    Supply labels in graph row order. Pandas indices are ignored. Edges touching missing labels are excluded. Per-domain
    F1 scores are averaged over domains represented on remaining edges.
    n_classes optionally pads this average with zero-scoring domains.
    Returns NaN if no valid edges remain.

    Edge weights and self-edges are ignored.
    """
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")

    if n_classes is not None:
        if (
            isinstance(n_classes, (bool, np.bool_))
            or not isinstance(n_classes, (int, np.integer))
            or n_classes < 1
        ):
            raise ValueError("n_classes must be a positive integer or None.")

    row, col = _edge_index_from_neighbors(neighbors)

    if np.shape(neighbors) != (len(labels), len(labels)):
        raise ValueError("neighbors must have shape (len(labels), len(labels)).")

    # Factorization assigns the code -1 to missing labels.
    codes, _ = pd.factorize(labels, sort=False)
    left, right = codes[row], codes[col]

    # Positional filtering avoids pandas index alignment.
    valid = (left >= 0) & (right >= 0)

    if not valid.any():
        return float("nan")

    scores = f1_score(
        left[valid],
        right[valid],
        average=None,
        zero_division=0,
    )

    if n_classes is None:
        return float(scores.mean())

    if n_classes < len(scores):
        raise ValueError(
            f"n_classes={n_classes} is smaller than observed classes={len(scores)}."
        )

    # Equivalent to padding missing class scores with zeros.
    return float(scores.sum() / n_classes)


def mean_fide_score(
    labels,
    neighbors,
    groups=None,
    n_classes: int | None = None,
) -> float:
    """Compute FIDE per slide/group and take their unweighted mean.

    With groups=None, compute a single global FIDE. Otherwise, exclude
    cross-group edges and cells with missing group IDs. Groups without
    valid edges are omitted from the mean. Return NaN if none remain.
    All inputs must share the same positional cell order.
    """
    labels = np.asarray(labels)

    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")

    if groups is None:
        return fide_score(labels, neighbors, n_classes=n_classes)

    groups = np.asarray(groups)

    if groups.ndim != 1 or len(groups) != len(labels):
        raise ValueError("groups must be one-dimensional and match labels in length.")

    graph = sparse.csr_matrix(neighbors)

    if graph.shape != (len(labels), len(labels)):
        raise ValueError("neighbors must have shape (len(labels), len(labels)).")

    group_codes, group_names = pd.factorize(groups, sort=False)
    scores = []

    for code in range(len(group_names)):
        idx = np.flatnonzero(group_codes == code)

        score = fide_score(
            labels[idx],
            graph[idx][:, idx],
            n_classes=n_classes,
        )

        if np.isfinite(score):
            scores.append(score)

    return float(np.mean(scores)) if scores else float("nan")


def compute_spatial_fragmentation(
    labels,
    coords=None,
    neighbors=None,
    n_neighbors: int = 8,
    tiny_component_max_size: int = 3,
) -> Dict[str, Any]:
    """
    Compute same-label spatial fragmentation metrics.

    Primary K-selection metric:
        tiny_component_cell_fraction
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or pd.isna(labels).any():
        raise ValueError("Supply one nonmissing label per cell.")
    if tiny_component_max_size < 0:
        raise ValueError("tiny_component_max_size must be nonnegative.")
    n = labels.shape[0]

    if neighbors is None:
        if coords is None:
            raise ValueError("Either coords or neighbors must be supplied.")
        neighbors = build_spatial_knn_graph(
            coords,
            n_neighbors=int(n_neighbors),
            symmetric=True,
        )
    neighbors = sparse.csr_matrix(neighbors)
    if neighbors.shape != (n, n):
        raise ValueError("Provide a square adjacency matrix with one row per cell.")
    row, col = _edge_index_from_neighbors(neighbors)
    same = labels[row] == labels[col]
    # A single connected-components pass avoids a full scan for every domain.
    within = sparse.csr_matrix(
        (np.ones(int(same.sum()), dtype=np.uint8), (row[same], col[same])), shape=(n, n)
    )
    n_components_total, components = connected_components(within, directed=False)
    component_sizes_arr = np.bincount(components)
    tiny_cells = component_sizes_arr[component_sizes_arr <= tiny_component_max_size].sum()
    singleton_cells = np.count_nonzero(component_sizes_arr == 1)
    continuity = spatial_edge_continuity(labels, neighbors)
    fide = fide_score(labels, neighbors)
    return {
        "spatial_graph_k": int(n_neighbors),
        "tiny_component_max_size": int(tiny_component_max_size),
        "n_same_label_components": int(n_components_total),
        "median_same_label_component_size": (
            float(np.median(component_sizes_arr)) if component_sizes_arr.size else np.nan
        ),
        "tiny_component_cell_count": int(tiny_cells),
        "tiny_component_cell_fraction": float(tiny_cells / n) if n > 0 else np.nan,
        "singleton_component_cell_count": int(singleton_cells),
        "singleton_component_cell_fraction": float(singleton_cells / n) if n > 0 else np.nan,
        "FIDE": fide,
        **{f"spatial_{k}": v for k, v in continuity.items()},
    }


def add_labels_from_csv(
    adata,
    csv_path,
    label_col: str,
    out_col: str | None = None,
    cell_id_col: str = "cell_id",
    categorical: bool = True,
    overwrite: bool = False,
    strict: bool = True,
):
    """
    Add a label column from an external CSV to adata.obs.

    Parameters
    ----------
    adata:
        AnnData object to modify.
    csv_path:
        CSV containing cell IDs and labels.
    label_col:
        Column in the CSV containing the labels to add.
    out_col:
        Name of the new adata.obs column. If None, uses label_col.
    cell_id_col:
        Column in the CSV containing cell IDs matching adata.obs_names.
    categorical:
        Whether to store the labels as pandas categorical.
    overwrite:
        Whether to overwrite out_col if it already exists in adata.obs.
    strict:
        If True, require every adata.obs cell to have a matching label.
        If False, unmatched cells get NA.

    Returns
    -------
    adata:
        Same AnnData object with new obs column added.
    """
    if out_col is None:
        out_col = label_col

    if out_col in adata.obs.columns and not overwrite:
        raise ValueError(
            f"adata.obs[{out_col!r}] already exists. Set overwrite=True to replace it."
        )

    labels_df = pd.read_csv(csv_path, dtype={cell_id_col: str})
    if not adata.obs_names.astype(str).is_unique or adata.obs_names.hasnans:
        raise ValueError("Observation IDs must be unique and nonmissing.")

    if cell_id_col not in labels_df.columns:
        raise ValueError(
            f"cell_id_col {cell_id_col!r} not found in CSV. "
            f"Available columns: {list(labels_df.columns)}"
        )

    if label_col not in labels_df.columns:
        raise ValueError(
            f"label_col {label_col!r} not found in CSV. "
            f"Available columns: {list(labels_df.columns)}"
        )

    if labels_df[cell_id_col].isna().any() or labels_df[cell_id_col].str.strip().eq("").any():
        raise ValueError("CSV cell IDs must be nonempty.")

    if labels_df[cell_id_col].duplicated().any():
        dupes = (
            labels_df.loc[labels_df[cell_id_col].duplicated(), cell_id_col].head(10).tolist()
        )
        raise ValueError(
            f"CSV contains duplicated cell IDs in {cell_id_col!r}. Examples: {dupes}"
        )

    label_map = labels_df.set_index(cell_id_col)[label_col]

    obs_ids = adata.obs_names.astype(str)
    mapped = pd.Series(obs_ids, index=adata.obs_names).map(label_map)

    n_missing = int(mapped.isna().sum())
    if strict and n_missing > 0:
        missing_examples = mapped.index[mapped.isna()].astype(str).tolist()[:10]
        raise ValueError(
            f"{n_missing} / {adata.n_obs} adata cells were missing labels from CSV. "
            f"Examples: {missing_examples}"
        )

    adata.obs[out_col] = mapped

    if categorical:
        adata.obs[out_col] = adata.obs[out_col].astype("category")

    return adata


def match_clusters_to_ground_truth(
    df,
    cluster_col,
    gt_col,
    dropna=True,
):
    """
    Match each clustering label to the ground-truth label with which it has
    the largest overlap.

    This is a many-to-one match: multiple clusters may map to the same
    ground-truth label.

    Returns
    -------
    match_df : pd.DataFrame
        One row per cluster, containing:
        - matched ground-truth label
        - overlap count
        - cluster size
        - fraction of the cluster assigned to the matched GT label
        - GT group size
        - fraction of the GT group captured by the cluster

    overlap_df : pd.DataFrame
        Full cluster-by-ground-truth overlap count table.
    """
    data = df.loc[:, list(dict.fromkeys([cluster_col, gt_col]))].copy()
    if not data.columns.is_unique:
        raise ValueError("Column names must be unique.")
    if dropna:
        data = data.dropna(subset=[cluster_col, gt_col])
    if data.empty:
        raise ValueError("No rows remain to match.")
    for col in data.columns:
        if isinstance(data[col].dtype, pd.CategoricalDtype):
            data[col] = data[col].cat.remove_unused_categories()

    overlap_df = pd.crosstab(
        data[cluster_col],
        data[gt_col],
        dropna=False,
    )

    records = []

    for cluster_label, overlaps in overlap_df.iterrows():
        matched_gt = overlaps.idxmax()
        overlap_count = overlaps.loc[matched_gt]

        cluster_size = overlaps.sum()
        gt_size = overlap_df[matched_gt].sum()

        records.append(
            {
                cluster_col: cluster_label,
                f"matched_{gt_col}": matched_gt,
                "overlap_count": int(overlap_count),
                "cluster_size": int(cluster_size),
                "cluster_fraction": overlap_count / cluster_size,
                "gt_size": int(gt_size),
                "gt_fraction": overlap_count / gt_size,
            }
        )

    match_df = pd.DataFrame(records)

    return match_df, overlap_df


def map_labels_to_reference(
    labels_ref,
    labels_target,
    coords=None,
    one_to_one: bool = True,
    min_jaccard: float = 0.05,
    min_target_overlap: float = 0.0,
    max_centroid_distance=None,
    unmatched_prefix: str = "unmatched",
):
    """
    Map one set of cluster labels to another for visual/color comparison.

    This is useful when two methods produce cluster labels on the same cells
    but the numeric labels are arbitrary. The function maps each target label
    to a reference label using cell-level overlap, optionally constrained by
    spatial centroid distance.

    Parameters
    ----------
    labels_ref:
        Reference labels. These define the color identities you want to reuse.
    labels_target:
        Target labels to be mapped onto reference labels.
    coords:
        Optional spatial coordinates, shape (n_cells, 2) or (n_cells, d).
        If supplied, centroid distance between candidate matched clusters is
        included in the report and can be filtered by max_centroid_distance.
    one_to_one:
        If True, use Hungarian matching so each reference label is matched to
        at most one target label. If False, each target label independently maps
        to its best-overlapping reference label.
    min_jaccard:
        Minimum Jaccard overlap required to accept a match.
    min_target_overlap:
        Minimum fraction of the target cluster covered by the matched reference
        cluster. This is overlap / target_cluster_size.
    max_centroid_distance:
        Optional maximum centroid distance allowed for a match. Only used when
        coords is supplied.
    unmatched_prefix:
        Prefix used to create fallback names for unmatched target labels.

    Returns
    -------
    mapped_target:
        Numpy array of mapped labels, same length as labels_target.
        Matched target labels are replaced by reference labels. Unmatched target
        labels become f"{unmatched_prefix}_{target_label}".
    mapping_df:
        DataFrame with one row per target label and match diagnostics.
    mapping:
        Dict mapping original target label -> mapped label.
    """

    if isinstance(labels_ref, pd.Series) and isinstance(labels_target, pd.Series):
        if not labels_ref.index.equals(labels_target.index):
            raise ValueError(
                "Reference and target Series must have identical indices and row order."
            )
    if not 0 <= min_jaccard <= 1 or not 0 <= min_target_overlap <= 1:
        raise ValueError("Overlap thresholds must be between 0 and 1.")
    if max_centroid_distance is not None and (coords is None or max_centroid_distance < 0):
        raise ValueError(
            "A centroid threshold requires coordinates and a nonnegative distance."
        )
    if len(labels_ref) == 0 or pd.isna(labels_ref).any() or pd.isna(labels_target).any():
        raise ValueError("Provide nonempty labels without missing values.")
    ref = pd.Series(labels_ref).astype(str).to_numpy()
    target = pd.Series(labels_target).astype(str).to_numpy()

    if ref.shape[0] != target.shape[0]:
        raise ValueError("labels_ref and labels_target must have the same length.")

    n = ref.shape[0]
    ref_labels = np.array(
        sorted(pd.unique(ref), key=lambda x: (0, int(x)) if x.isdecimal() else (1, x))
    )
    target_labels = np.array(
        sorted(pd.unique(target), key=lambda x: (0, int(x)) if x.isdecimal() else (1, x))
    )

    ref_to_idx = {lab: i for i, lab in enumerate(ref_labels)}
    target_to_idx = {lab: i for i, lab in enumerate(target_labels)}

    n_ref = len(ref_labels)
    n_target = len(target_labels)

    contingency = np.zeros((n_target, n_ref), dtype=int)

    for t_lab, r_lab in zip(target, ref):
        contingency[target_to_idx[t_lab], ref_to_idx[r_lab]] += 1

    target_sizes = contingency.sum(axis=1)
    ref_sizes = contingency.sum(axis=0)

    # Jaccard = intersection / union.
    union = target_sizes[:, None] + ref_sizes[None, :] - contingency
    jaccard = np.divide(
        contingency,
        union,
        out=np.zeros_like(contingency, dtype=float),
        where=union > 0,
    )

    # Fraction of target cluster covered by reference cluster.
    target_overlap = np.divide(
        contingency,
        target_sizes[:, None],
        out=np.zeros_like(contingency, dtype=float),
        where=target_sizes[:, None] > 0,
    )

    centroid_dist = None
    if coords is not None:
        coords = np.asarray(coords, dtype=float)
        if coords.ndim != 2 or coords.shape[0] != n or not np.isfinite(coords).all():
            raise ValueError("coords must have shape (n_cells, n_dims).")

        ref_centroids = {}
        target_centroids = {}

        for lab in ref_labels:
            ref_centroids[lab] = coords[ref == lab].mean(axis=0)

        for lab in target_labels:
            target_centroids[lab] = coords[target == lab].mean(axis=0)

        centroid_dist = np.zeros((n_target, n_ref), dtype=float)
        for i, t_lab in enumerate(target_labels):
            for j, r_lab in enumerate(ref_labels):
                centroid_dist[i, j] = float(
                    np.linalg.norm(target_centroids[t_lab] - ref_centroids[r_lab])
                )

    valid = (jaccard >= min_jaccard) & (target_overlap >= min_target_overlap)

    if centroid_dist is not None and max_centroid_distance is not None:
        valid = valid & (centroid_dist <= float(max_centroid_distance))

    score = np.where(valid, jaccard, -1.0)
    if one_to_one:
        row_ind, col_ind = linear_sum_assignment(-score)
        assignments = dict(zip(row_ind, col_ind))
    else:
        assignments = dict(enumerate(score.argmax(axis=1)))

    mapping = {}
    rows = []
    # Report the highest raw overlap as a diagnostic for unmatched targets.
    for i in [*assignments, *(i for i in range(n_target) if i not in assignments)]:
        assigned = i in assignments
        j = assignments[i] if assigned else int(np.argmax(jaccard[i]))
        t_lab, r_lab = target_labels[i], ref_labels[j]
        accepted = bool(assigned and valid[i, j])
        mapping[t_lab] = r_lab if accepted else f"{unmatched_prefix}_{t_lab}"
        row = {
            "target_label": t_lab,
            "mapped_label": mapping[t_lab],
            "reference_label": r_lab if accepted or not assigned else None,
            "accepted": accepted,
            "overlap_n_cells": int(contingency[i, j]),
            "target_size": int(target_sizes[i]),
            "reference_size": int(ref_sizes[j]),
            "jaccard": float(jaccard[i, j]),
            "target_overlap": float(target_overlap[i, j]),
        }
        if not assigned:
            row["reject_reason"] = "unassigned_by_one_to_one_matching"
        if centroid_dist is not None:
            row["centroid_distance"] = float(centroid_dist[i, j])
        rows.append(row)
    mapping_df = (
        pd.DataFrame(rows)
        .sort_values(["accepted", "jaccard", "target_overlap"], ascending=False)
        .reset_index(drop=True)
    )

    mapped_target = np.array([mapping[str(x)] for x in target], dtype=object)

    return mapped_target, mapping_df, mapping


def compute_label_agreement_metrics(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    dropna: bool = True,
    prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute agreement metrics between two categorical label columns.

    Parameters
    ----------
    df
        DataFrame containing the two label columns.
    col_a
        First label column, often predicted labels.
    col_b
        Second label column, often ground-truth labels.
    dropna
        If True, remove rows where either label is missing.
        If False, missing values are converted to the string "__NA__".
    prefix
        Optional prefix for metric names.

    Returns
    -------
    dict
        Dictionary containing AMI, ARI, V-measure, homogeneity,
        completeness, NMI, number of observations, and cluster counts.

    Notes
    -----
    Homogeneity is directional:
        homogeneity_score(labels_true, labels_pred)

    Here we treat col_b as the reference/ground-truth labels and col_a as
    predicted labels.
    """
    missing = [c for c in [col_a, col_b] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    sub = df.loc[:, list(dict.fromkeys([col_a, col_b]))].copy()

    if dropna:
        sub = sub.dropna(subset=[col_a, col_b])
    else:
        sub = sub.astype(object).fillna("__NA__")

    n = int(len(sub))

    key_prefix = f"{prefix}_" if prefix else ""

    if n == 0:
        return {
            f"{key_prefix}label_col_a": col_a,
            f"{key_prefix}label_col_b": col_b,
            f"{key_prefix}n_obs": 0,
            f"{key_prefix}n_labels_a": 0,
            f"{key_prefix}n_labels_b": 0,
            f"{key_prefix}AMI": np.nan,
            f"{key_prefix}ARI": np.nan,
            f"{key_prefix}V_measure": np.nan,
            f"{key_prefix}homogeneity": np.nan,
            f"{key_prefix}completeness": np.nan,
            f"{key_prefix}NMI": np.nan,
        }

    labels_pred = sub[col_a].astype(str).to_numpy()
    labels_true = sub[col_b].astype(str).to_numpy()

    return {
        f"{key_prefix}label_col_a": col_a,
        f"{key_prefix}label_col_b": col_b,
        f"{key_prefix}n_obs": n,
        f"{key_prefix}n_labels_a": int(pd.unique(labels_pred).size),
        f"{key_prefix}n_labels_b": int(pd.unique(labels_true).size),
        f"{key_prefix}AMI": float(adjusted_mutual_info_score(labels_true, labels_pred)),
        f"{key_prefix}ARI": float(adjusted_rand_score(labels_true, labels_pred)),
        f"{key_prefix}V_measure": float(v_measure_score(labels_true, labels_pred)),
        f"{key_prefix}homogeneity": float(homogeneity_score(labels_true, labels_pred)),
        f"{key_prefix}completeness": float(completeness_score(labels_true, labels_pred)),
        f"{key_prefix}NMI": float(normalized_mutual_info_score(labels_true, labels_pred)),
    }


def _column_names(columns: Sequence[str], argument: str) -> tuple[str, ...]:
    if isinstance(columns, (str, bytes)):
        raise ValueError(f"{argument} must be a sequence of column names, not a string.")
    names = tuple(columns)
    if not names or any(not isinstance(name, str) for name in names):
        raise ValueError(f"{argument} must contain at least one string column name.")
    if len(set(names)) != len(names):
        raise ValueError(f"{argument} contains duplicate column names.")
    return names


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    # Covers NaN, NaT and pandas.NA.
    try:
        return bool(value != value)
    except TypeError:
        # pandas.NA propagates through comparison and has no truth value.
        if type(value).__name__ == "NAType":
            return True
        raise ValueError("Labels must be scalar, hashable values.") from None
    except ValueError:
        raise ValueError("Labels must be scalar, hashable values.") from None


def compute_persistent_triplet_agreement(
    obs: Any,
    pred_cols: Sequence[str],
    gt_cols: Sequence[str],
    *,
    missing: Literal["raise", "drop"] = "raise",
    unresolved_gt: Literal["raise", "skip"] = "raise",
    k_values: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare the first persistent meeting of each pair in a region triple.

    Supply aligned predicted and nested reference columns from fine to coarse,
    one per stage. The finest reference partition defines regions. Two cells
    meet persistently at the first stage after which all their labels coincide.
    The calculation uses an implicit common root and exact counts.

    Each evaluated triple of regions has equal weight. The ranked score requires
    all three meeting stages to agree. The relative score requires only the same
    closest pair. Set unresolved_gt="skip" to omit unresolved reference triples.
    Missing labels raise unless missing="drop" is used for joint filtering.

    Returns the two scores, error fractions, coverage and a per_triplet report.
    """
    pred_cols = _column_names(pred_cols, "pred_cols")
    gt_cols = _column_names(gt_cols, "gt_cols")
    if len(pred_cols) != len(gt_cols):
        raise ValueError(
            "pred_cols and gt_cols must have the same length and refer to the "
            "same resolutions in the same fine-to-coarse order."
        )
    if k_values is not None:
        k_values = tuple(k_values)
        if len(k_values) != len(pred_cols):
            raise ValueError("k_values must have one value per predicted/GT column.")
        if any(
            isinstance(k, bool) or not isinstance(k, Integral) or k <= 0 for k in k_values
        ):
            raise ValueError("k_values must contain positive integers.")
        k_values = tuple(int(k) for k in k_values)
        if any(fine <= coarse for fine, coarse in zip(k_values, k_values[1:])):
            raise ValueError("k_values must be strictly decreasing (fine to coarse).")
    if missing not in {"raise", "drop"}:
        raise ValueError("missing must be 'raise' or 'drop'.")
    if unresolved_gt not in {"raise", "skip"}:
        raise ValueError("unresolved_gt must be 'raise' or 'skip'.")
    if getattr(getattr(obs, "columns", None), "is_unique", True) is False:
        raise ValueError("obs has duplicate column names.")

    all_cols = tuple(dict.fromkeys((*pred_cols, *gt_cols)))
    raw: dict[str, list[Any]] = {}
    for col in all_cols:
        try:
            raw[col] = list(obs[col])
        except KeyError:
            raise ValueError(f"Missing column: {col!r}.") from None
    lengths = {len(values) for values in raw.values()}
    if len(lengths) != 1:
        raise ValueError("All selected columns must have the same number of rows.")
    n_input = lengths.pop()
    if not n_input:
        raise ValueError("obs has no rows.")

    keep: list[int] = []
    for row in range(n_input):
        absent = [col for col in all_cols if _is_missing(raw[col][row])]
        if absent:
            if missing == "raise":
                raise ValueError(
                    f"Missing label at row position {row}, column {absent[0]!r}. "
                    "Use missing='drop' to remove incomplete rows jointly."
                )
            continue
        keep.append(row)
    if not keep:
        raise ValueError("No complete rows remain after missing-data filtering.")

    # Encode each column independently, preserving arbitrary scalar labels.
    encoded: dict[str, list[int]] = {}
    original_labels: dict[str, list[Any]] = {}
    for col in all_cols:
        label_ids: dict[Any, int] = {}
        labels: list[Any] = []
        codes: list[int] = []
        for row in keep:
            value = raw[col][row]
            try:
                if value not in label_ids:
                    label_ids[value] = len(labels)
                    labels.append(value)
                codes.append(label_ids[value])
            except TypeError:
                raise ValueError(
                    f"Label at row position {row}, column {col!r}, is not hashable."
                ) from None
        encoded[col] = codes
        original_labels[col] = labels

    for fine_col, coarse_col in zip(gt_cols, gt_cols[1:]):
        parents: dict[int, int] = {}
        for fine, coarse in zip(encoded[fine_col], encoded[coarse_col]):
            if fine in parents and parents[fine] != coarse:
                raise ValueError(
                    f"Ground truth is not nested from {fine_col!r} to {coarse_col!r}. "
                    "Supply ground-truth columns in fine-to-coarse order."
                )
            parents[fine] = coarse

    region_labels = original_labels[gt_cols[0]]
    n_regions = len(region_labels)
    if n_regions < 3:
        raise ValueError("At least three populated ground-truth regions are required.")
    region_codes = encoded[gt_cols[0]]
    sizes = [0] * n_regions
    truth_paths: list[tuple[int, ...] | None] = [None] * n_regions
    trajectory_counts: dict[tuple[int, ...], list[int]] = {}
    for row, region in enumerate(region_codes):
        sizes[region] += 1
        if truth_paths[region] is None:
            truth_paths[region] = tuple(encoded[col][row] for col in gt_cols)
        trajectory = tuple(encoded[col][row] for col in pred_cols)
        if trajectory not in trajectory_counts:
            trajectory_counts[trajectory] = [0] * n_regions
        trajectory_counts[trajectory][region] += 1

    # Each node stores regional cell counts. Dropping the first trajectory
    # coordinate builds the next persistent level. Include an implicit root.
    node_counts: list[list[int]] = []
    children: list[list[int]] = []
    parents: list[int | None] = []
    node_stages: list[int] = []
    level: dict[tuple[int, ...], int] = {}
    for trajectory, counts in trajectory_counts.items():
        level[trajectory] = len(node_counts)
        node_counts.append(counts)
        children.append([])
        parents.append(None)
        node_stages.append(0)
    persistent_n_groups = [len(level)]
    for stage in range(1, len(pred_cols) + 1):
        next_level: dict[tuple[int, ...], int] = {}
        for suffix, child in level.items():
            parent_suffix = suffix[1:]
            if parent_suffix not in next_level:
                next_level[parent_suffix] = len(node_counts)
                node_counts.append([0] * n_regions)
                children.append([])
                parents.append(None)
                node_stages.append(stage)
            parent = next_level[parent_suffix]
            children[parent].append(child)
            parents[child] = parent
            for region in range(n_regions):
                node_counts[parent][region] += node_counts[child][region]
        level = next_level
        persistent_n_groups.append(len(level))

    def ancestor_at_stage(node: int, target_stage: int) -> int:
        while node_stages[node] < target_stage:
            parent = parents[node]
            assert parent is not None
            node = parent
        return node

    # Pairs that meet for the first time at each node, using exact integers.
    pair_events: dict[tuple[int, int], list[int]] = {}
    truth_times: dict[tuple[int, int], int] = {}
    for a, b in combinations(range(n_regions), 2):
        pair_events[a, b] = [
            counts[a] * counts[b]
            - sum(node_counts[c][a] * node_counts[c][b] for c in children[node])
            for node, counts in enumerate(node_counts)
        ]
        path_a, path_b = truth_paths[a], truth_paths[b]
        assert path_a is not None and path_b is not None
        truth_times[a, b] = next(
            (s for s, (x, y) in enumerate(zip(path_a, path_b)) if x == y),
            len(gt_cols),  # Implicit common root.
        )

    rows: list[dict[str, Any]] = []
    for a, b, c in combinations(range(n_regions), 3):
        pairs = ((a, b), (a, c), (b, c))
        times = [truth_times[pair] for pair in pairs]
        first = min(times)
        resolved = times.count(first) == 1
        if not resolved and unresolved_gt == "raise":
            labels = (region_labels[a], region_labels[b], region_labels[c])
            raise ValueError(
                f"Ground-truth region triple {labels!r} has no uniquely closest pair. "
                "Supply more resolved ground truth or set unresolved_gt='skip'."
            )
        pair_counts = [
            sum(
                event_count * (sizes[outside] - counts[outside])
                for event_count, counts in zip(pair_events[pair], node_counts)
            )
            for pair, outside in zip(pairs, (c, b, a))
        ]
        total = sizes[a] * sizes[b] * sizes[c]
        unresolved_count = total - sum(pair_counts)
        assert unresolved_count >= 0
        expected_pair = pairs[times.index(first)] if resolved else None
        relative_correct = pair_counts[times.index(first)] if resolved else None
        correct = None
        wrong_stage = None
        wrong_topology = None
        wrong = None
        if resolved:
            # A resolved true triple has one first meeting and two equal later
            # meetings. Retain both stages, including an implicit-root meeting.
            second = max(times)
            assert times.count(second) == 2 and expected_pair is not None
            outside = next(region for region in (a, b, c) if region not in expected_pair)
            correct = 0
            for node, event_count in enumerate(pair_events[expected_pair]):
                if node_stages[node] != first or event_count == 0:
                    continue
                before = ancestor_at_stage(node, second - 1)
                after = parents[before]
                assert after is not None
                newly_joining = node_counts[after][outside] - node_counts[before][outside]
                correct += event_count * newly_joining
            assert relative_correct is not None and 0 <= correct <= relative_correct
            wrong_stage = relative_correct - correct
            wrong_topology = sum(pair_counts) - relative_correct
            wrong = wrong_stage + wrong_topology
        rows.append(
            {
                "region_a": region_labels[a],
                "region_b": region_labels[b],
                "region_c": region_labels[c],
                "true_pair": tuple(region_labels[x] for x in expected_pair)
                if expected_pair is not None
                else None,
                "evaluated": resolved,
                "true_meeting_stages": tuple(times),
                "true_first_merge_stage": first if resolved else None,
                "true_second_merge_stage": max(times) if resolved else None,
                "score": correct / total if correct is not None else None,
                "ranked_score": correct / total if correct is not None else None,
                "relative_score": relative_correct / total
                if relative_correct is not None
                else None,
                "wrong_fraction": wrong / total if wrong is not None else None,
                "wrong_stage_fraction": wrong_stage / total
                if wrong_stage is not None
                else None,
                "wrong_topology_fraction": wrong_topology / total
                if wrong_topology is not None
                else None,
                "unresolved_fraction": unresolved_count / total,
                "probability_ab": pair_counts[0] / total,
                "probability_ac": pair_counts[1] / total,
                "probability_bc": pair_counts[2] / total,
                "total_cell_triplets": total,
                "correct_cell_triplets": correct,
                "relative_correct_cell_triplets": relative_correct,
                "wrong_cell_triplets": wrong,
                "wrong_stage_cell_triplets": wrong_stage,
                "wrong_topology_cell_triplets": wrong_topology,
                "unresolved_cell_triplets": unresolved_count,
            }
        )

    evaluated = [row for row in rows if row["evaluated"]]
    n_evaluated = len(evaluated)

    def mean(key: str) -> float:
        return fsum(row[key] for row in evaluated) / n_evaluated if n_evaluated else nan

    return {
        "metric": "ranked_persistent_triplet_agreement",
        "metric_version": 2,
        "score": mean("score"),
        "ranked_score": mean("score"),
        "relative_score": mean("relative_score"),
        "wrong_fraction": mean("wrong_fraction"),
        "wrong_stage_fraction": mean("wrong_stage_fraction"),
        "wrong_topology_fraction": mean("wrong_topology_fraction"),
        "unresolved_fraction": mean("unresolved_fraction"),
        "n_input_cells": n_input,
        "n_cells": len(keep),
        "n_dropped_cells": n_input - len(keep),
        "n_regions": n_regions,
        "n_region_triplets": len(rows),
        "n_evaluated_triplets": n_evaluated,
        "n_unresolved_gt_triplets": len(rows) - n_evaluated,
        "gt_triplet_coverage": n_evaluated / len(rows),
        "n_trajectories": len(trajectory_counts),
        "region_sizes": dict(zip(region_labels, sizes)),
        "pred_cols": pred_cols,
        "gt_cols": gt_cols,
        "k_values": k_values,
        "stage_grid": [
            {
                "stage": stage,
                "k": k_values[stage] if k_values is not None else None,
                "pred_col": pred_col,
                "gt_col": gt_col,
                "implicit_root": False,
            }
            for stage, (pred_col, gt_col) in enumerate(zip(pred_cols, gt_cols))
        ]
        + [
            {
                "stage": len(pred_cols),
                "k": 1,
                "pred_col": None,
                "gt_col": None,
                "implicit_root": True,
            }
        ],
        "persistent_n_groups_by_stage": persistent_n_groups,
        "missing": missing,
        "unresolved_gt": unresolved_gt,
        "per_triplet": rows,
    }


def _clean_label_series(s: pd.Series, na_label: str = "__NA__") -> pd.Series:
    """Convert labels to object dtype and replace missing labels with a sentinel."""
    out = pd.Series(s, copy=False).astype("object")
    return out.where(~pd.isna(out), na_label)


def _make_work_frame(
    obs: pd.DataFrame,
    ctmap_cols: Sequence[str],
    gt_cols: Sequence[str],
    na_label: str = "__NA__",
) -> pd.DataFrame:
    """Copy only the required columns and normalize missing labels."""
    if not obs.columns.is_unique or obs.empty:
        raise ValueError("obs must have unique columns and at least one row.")
    cols = list(dict.fromkeys([*ctmap_cols, *gt_cols]))
    missing = [c for c in cols if c not in obs.columns]
    if missing:
        raise ValueError(f"Missing required columns in obs: {missing}")

    work = pd.DataFrame(index=obs.index)
    for col in cols:
        work[col] = _clean_label_series(obs[col], na_label=na_label).to_numpy()

    return work


def _dominant_label_and_purity(values: pd.Series) -> Tuple[Any, float, int]:
    """Return dominant label, dominant-label fraction, and dominant count."""
    n = len(values)
    if n == 0:
        return None, np.nan, 0

    counts = values.value_counts(dropna=False)
    dominant_label = counts.index[0]
    dominant_count = int(counts.iloc[0])
    purity = float(dominant_count / n)

    return dominant_label, purity, dominant_count


def _safe_fraction(num: float, den: float) -> float:
    return float(num / den) if den else np.nan


def _nanmean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def cluster_gt_purity_table(
    obs: pd.DataFrame,
    ctmap_cols: Sequence[str],
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    purity_threshold: float = 0.8,
    mixed_label: str = "mixed",
    na_label: str = "__NA__",
) -> pd.DataFrame:
    """
    For every CTMap cluster at every CTMap level, assign the deepest GT level
    for which the cluster is sufficiently pure.

    Parameters
    ----------
    obs
        DataFrame with one row per cell/spot.
    ctmap_cols
        CTMap label columns ordered from fine -> coarse.
        Example: ["ctmap_k25", "ctmap_k24", ..., "ctmap_k2"].
    gt_cols
        Ground-truth hierarchy columns ordered from fine -> coarse.
        Example: ("gt_fine", "gt_medium", "gt_coarse").
    purity_threshold
        Minimum dominant-label fraction required to assign a CTMap cluster
        to a GT level.
    mixed_label
        Label used when no GT level passes the purity threshold.
    na_label
        Sentinel used for missing labels.

    Returns
    -------
    pd.DataFrame
        One row per CTMap cluster per CTMap level.

    Interpretation
    --------------
    If a CTMap cluster has:
        fine purity   = 0.45
        medium purity = 0.87
        coarse purity = 0.98

    then it is assigned to the GT medium level.
    """
    if not 0 <= purity_threshold <= 1:
        raise ValueError("purity_threshold must be between 0 and 1.")

    ctmap_cols = _column_names(ctmap_cols, "ctmap_cols")
    gt_cols = _column_names(gt_cols, "gt_cols")

    work = _make_work_frame(obs, ctmap_cols=ctmap_cols, gt_cols=gt_cols, na_label=na_label)

    rows = []

    for ct_level_idx, ct_col in enumerate(ctmap_cols):
        grouped = work.groupby(ct_col, sort=False, dropna=False).indices

        for ct_cluster, pos in grouped.items():
            pos = np.asarray(pos, dtype=int)
            sub = work.iloc[pos]
            size = int(len(sub))

            row: Dict[str, Any] = {
                "ctmap_level": ct_col,
                "ctmap_level_index": int(ct_level_idx),
                "ctmap_cluster": ct_cluster,
                "size": size,
            }

            assigned_depth = mixed_label
            assigned_rank = np.nan
            assigned_label = None
            assigned_purity = 0.0

            for gt_rank, gt_col in enumerate(gt_cols):
                dominant_label, purity, dominant_count = _dominant_label_and_purity(
                    sub[gt_col]
                )

                row[f"{gt_col}_dominant"] = dominant_label
                row[f"{gt_col}_purity"] = purity
                row[f"{gt_col}_dominant_count"] = dominant_count

                # GT columns are ordered fine -> coarse.
                # The first passing level is therefore the deepest compatible GT node.
                if assigned_depth == mixed_label and purity >= purity_threshold:
                    assigned_depth = gt_col
                    assigned_rank = int(gt_rank)
                    assigned_label = dominant_label
                    assigned_purity = purity

            row["assigned_gt_depth"] = assigned_depth
            row["assigned_gt_rank"] = assigned_rank
            row["assigned_gt_label"] = assigned_label
            row["assigned_gt_purity"] = float(assigned_purity)

            rows.append(row)

    return pd.DataFrame(rows)


def cluster_gt_dice_table(
    obs,
    ctmap_cols,
    gt_cols=("substructure", "structure", "division", "category"),
    min_dice=0.15,
    min_ctmap_overlap=0.0,
    min_gt_overlap=0.0,
    mixed_label="mixed",
    na_label="__NA__",
):
    """
    Assign each CTMap cluster to a GT hierarchy depth/label using Dice overlap.

    Dice = 2 * overlap / (CTMap cluster size + GT label size)

    Assignment rule:
        choose the finest GT depth where the best GT label passes min_dice.
        within that depth, choose the label with highest Dice.
    """
    ctmap_cols = _column_names(ctmap_cols, "ctmap_cols")
    gt_cols = _column_names(gt_cols, "gt_cols")

    if not all(
        0 <= threshold <= 1 for threshold in (min_ctmap_overlap, min_gt_overlap, min_dice)
    ):
        raise ValueError("Dice and overlap thresholds must be between 0 and 1.")
    work = _make_work_frame(
        obs=obs,
        ctmap_cols=ctmap_cols,
        gt_cols=gt_cols,
        na_label=na_label,
    )

    gt_rank = {gt_col: rank for rank, gt_col in enumerate(gt_cols)}

    gt_size_maps = {
        gt_col: work[gt_col].value_counts(dropna=False).to_dict() for gt_col in gt_cols
    }

    rows = []

    for ct_level_idx, ct_col in enumerate(ctmap_cols):
        grouped = work.groupby(ct_col, sort=False, dropna=False).indices

        for ct_cluster, pos in grouped.items():
            pos = np.asarray(pos, dtype=int)
            ct_size = int(len(pos))

            candidate_rows = []

            for gt_col in gt_cols:
                overlap_counts = (
                    work.iloc[pos][gt_col].astype("object").value_counts(dropna=False)
                )

                for gt_label, overlap_n in overlap_counts.items():
                    overlap_n = int(overlap_n)
                    gt_size = int(gt_size_maps[gt_col].get(gt_label, 0))

                    ctmap_overlap = overlap_n / ct_size if ct_size > 0 else np.nan
                    gt_overlap = overlap_n / gt_size if gt_size > 0 else np.nan

                    denom = ct_size + gt_size
                    dice = 2 * overlap_n / denom if denom > 0 else np.nan

                    union = ct_size + gt_size - overlap_n
                    jaccard = overlap_n / union if union > 0 else np.nan

                    candidate_rows.append(
                        {
                            "gt_depth": gt_col,
                            "gt_rank": int(gt_rank[gt_col]),
                            "gt_label": gt_label,
                            "overlap_n_cells": overlap_n,
                            "ctmap_size": ct_size,
                            "gt_size": gt_size,
                            "ctmap_overlap": float(ctmap_overlap),
                            "gt_overlap": float(gt_overlap),
                            "dice": float(dice),
                            "jaccard": float(jaccard),
                        }
                    )

            candidates = pd.DataFrame(candidate_rows)

            if candidates.empty:
                rows.append(
                    {
                        "ctmap_level": ct_col,
                        "ctmap_level_index": int(ct_level_idx),
                        "ctmap_cluster": ct_cluster,
                        "size": ct_size,
                        "assigned_gt_depth": mixed_label,
                        "assigned_gt_rank": np.nan,
                        "assigned_gt_label": None,
                        "assigned_gt_purity": 0.0,
                        "assigned_ctmap_overlap": 0.0,
                        "assigned_gt_overlap": 0.0,
                        "assigned_dice": 0.0,
                        "assigned_jaccard": 0.0,
                        "assignment_passed": False,
                        "assignment_method": "dice",
                    }
                )
                continue

            passing = candidates.loc[
                (candidates["dice"] >= float(min_dice))
                & (candidates["ctmap_overlap"] >= float(min_ctmap_overlap))
                & (candidates["gt_overlap"] >= float(min_gt_overlap))
            ].copy()

            if len(passing) > 0:
                # Finest passing GT depth first, then strongest Dice.
                best = passing.sort_values(
                    ["gt_rank", "dice", "ctmap_overlap", "gt_overlap"],
                    ascending=[True, False, False, False],
                ).iloc[0]

                assigned_depth = best["gt_depth"]
                assigned_rank = int(best["gt_rank"])
                assigned_label = best["gt_label"]
                assignment_passed = True

            else:
                # Keep best diagnostic candidate but mark as mixed.
                best = candidates.sort_values(
                    ["dice", "ctmap_overlap", "gt_overlap"],
                    ascending=[False, False, False],
                ).iloc[0]

                assigned_depth = mixed_label
                assigned_rank = np.nan
                assigned_label = best["gt_label"]
                assignment_passed = False

            rows.append(
                {
                    "ctmap_level": ct_col,
                    "ctmap_level_index": int(ct_level_idx),
                    "ctmap_cluster": ct_cluster,
                    "size": ct_size,
                    "assigned_gt_depth": assigned_depth,
                    "assigned_gt_rank": assigned_rank,
                    "assigned_gt_label": assigned_label,
                    # Compatibility with older downstream code.
                    # Here this is ctmap_overlap, not old purity threshold logic.
                    "assigned_gt_purity": float(best["ctmap_overlap"]),
                    "assigned_ctmap_overlap": float(best["ctmap_overlap"]),
                    "assigned_gt_overlap": float(best["gt_overlap"]),
                    "assigned_dice": float(best["dice"]),
                    "assigned_jaccard": float(best["jaccard"]),
                    "assigned_overlap_n_cells": int(best["overlap_n_cells"]),
                    "assigned_gt_size": int(best["gt_size"]),
                    "assignment_passed": bool(assignment_passed),
                    "assignment_method": "dice",
                    "min_dice": float(min_dice),
                    "min_ctmap_overlap": float(min_ctmap_overlap),
                    "min_gt_overlap": float(min_gt_overlap),
                    "best_nonmixed_gt_depth": best["gt_depth"],
                    "best_nonmixed_gt_label": best["gt_label"],
                }
            )

    return pd.DataFrame(rows)


def summarize_gt_depth_assignments(
    cluster_table: pd.DataFrame,
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    mixed_label: str = "mixed",
    size_col: str = "size",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Summarize how CTMap levels map to GT depths.

    Returns
    -------
    cluster_weighted
        Fraction of CTMap clusters assigned to GT fine/medium/coarse/mixed.
    cell_weighted
        Fraction of cells contained in CTMap clusters assigned to
        GT fine/medium/coarse/mixed.

    Notes
    -----
    Cell-weighted summaries are often more stable because tiny CTMap clusters
    do not receive the same weight as large tissue regions.
    """
    if cluster_table.empty:
        empty = pd.DataFrame()
        return empty, empty

    depth_order = list(gt_cols) + [mixed_label]

    level_order = (
        cluster_table[["ctmap_level", "ctmap_level_index"]]
        .drop_duplicates()
        .sort_values("ctmap_level_index")
    )

    cluster_weighted = (
        cluster_table.groupby(["ctmap_level", "assigned_gt_depth"], sort=False)
        .size()
        .reset_index(name="n_clusters")
    )

    cluster_weighted["fraction_clusters"] = cluster_weighted[
        "n_clusters"
    ] / cluster_weighted.groupby("ctmap_level")["n_clusters"].transform("sum")

    cell_weighted = (
        cluster_table.groupby(["ctmap_level", "assigned_gt_depth"], sort=False)[size_col]
        .sum()
        .reset_index(name="n_cells")
    )

    cell_weighted["fraction_cells"] = cell_weighted["n_cells"] / cell_weighted.groupby(
        "ctmap_level"
    )["n_cells"].transform("sum")

    cluster_weighted = cluster_weighted.merge(level_order, on="ctmap_level", how="left")
    cell_weighted = cell_weighted.merge(level_order, on="ctmap_level", how="left")

    cluster_weighted["assigned_gt_depth"] = pd.Categorical(
        cluster_weighted["assigned_gt_depth"],
        categories=depth_order,
        ordered=True,
    )

    cell_weighted["assigned_gt_depth"] = pd.Categorical(
        cell_weighted["assigned_gt_depth"],
        categories=depth_order,
        ordered=True,
    )

    cluster_weighted = cluster_weighted.sort_values(
        ["ctmap_level_index", "assigned_gt_depth"]
    ).reset_index(drop=True)

    cell_weighted = cell_weighted.sort_values(
        ["ctmap_level_index", "assigned_gt_depth"]
    ).reset_index(drop=True)

    return cluster_weighted, cell_weighted


def compute_lineage_monotonicity(
    obs: pd.DataFrame,
    ctmap_cols: Sequence[str],
    cluster_table: pd.DataFrame,
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    mixed_label: str = "mixed",
    mixed_policy: MixedPolicy = "ignore",
    na_label: str = "__NA__",
    return_per_leaf: bool = True,
) -> Dict[str, Any]:
    """
    Track each cell through CTMap levels and ask whether its assigned GT depth
    moves monotonically from fine -> coarse.

    A good lineage looks like:
        gt_fine -> gt_fine -> gt_medium -> gt_coarse

    A reversal looks like:
        gt_fine -> gt_coarse -> gt_medium

    Parameters
    ----------
    mixed_policy
        How to treat CTMap clusters assigned to `mixed`.

        "ignore":
            Exclude transitions involving mixed nodes from the denominator.

        "violation":
            Count transitions involving mixed nodes as non-monotone.

        "as_coarsest":
            Treat mixed as a level coarser than the coarsest GT level.

    Returns
    -------
    dict with:
        lineage_summary
        lineage_by_leaf, optional
    """
    ctmap_cols = tuple(ctmap_cols)
    gt_cols = tuple(gt_cols)

    if len(ctmap_cols) < 2:
        raise ValueError("At least two CTMap levels are required.")

    if mixed_policy not in {"ignore", "violation", "as_coarsest"}:
        raise ValueError("mixed_policy must be one of: ignore, violation, as_coarsest.")

    work = _make_work_frame(obs, ctmap_cols=ctmap_cols, gt_cols=[], na_label=na_label)

    rank_map = {gt_col: rank for rank, gt_col in enumerate(gt_cols)}
    mixed_rank = len(gt_cols) if mixed_policy == "as_coarsest" else np.nan

    n = len(work)
    n_levels = len(ctmap_cols)

    ranks = np.full((n, n_levels), np.nan, dtype=np.float32)
    is_mixed = np.zeros((n, n_levels), dtype=bool)
    is_missing_assignment = np.zeros((n, n_levels), dtype=bool)

    for level_idx, ct_col in enumerate(ctmap_cols):
        sub = cluster_table.loc[cluster_table["ctmap_level"] == ct_col]

        depth_by_cluster = dict(
            zip(
                sub["ctmap_cluster"].astype("object"),
                sub["assigned_gt_depth"].astype("object"),
            )
        )

        rank_by_cluster = {}
        for cluster, depth in depth_by_cluster.items():
            if depth == mixed_label:
                rank_by_cluster[cluster] = mixed_rank
            else:
                rank_by_cluster[cluster] = rank_map.get(depth, np.nan)

        depth_series = work[ct_col].map(depth_by_cluster)

        is_mixed[:, level_idx] = depth_series.eq(mixed_label).to_numpy()
        is_missing_assignment[:, level_idx] = depth_series.isna().to_numpy()

        ranks[:, level_idx] = work[ct_col].map(rank_by_cluster).to_numpy(dtype=np.float32)

    left = ranks[:, :-1]
    right = ranks[:, 1:]

    finite_pair = np.isfinite(left) & np.isfinite(right)
    mixed_pair = is_mixed[:, :-1] | is_mixed[:, 1:]
    missing_pair = is_missing_assignment[:, :-1] | is_missing_assignment[:, 1:]

    if mixed_policy == "ignore":
        valid = finite_pair
        monotone = valid & (right >= left)
    elif mixed_policy == "as_coarsest":
        valid = finite_pair
        monotone = valid & (right >= left)
    else:
        # mixed_policy == "violation"
        # Any assigned mixed transition is included in denominator but cannot be monotone.
        valid = ~missing_pair
        monotone = finite_pair & (right >= left) & ~mixed_pair

    reversal = valid & finite_pair & (right < left)

    valid_counts = valid.sum(axis=1)
    monotone_counts = monotone.sum(axis=1)

    cell_scores = np.full(n, np.nan, dtype=float)
    mask_has_valid = valid_counts > 0
    cell_scores[mask_has_valid] = (
        monotone_counts[mask_has_valid] / valid_counts[mask_has_valid]
    )

    fully_monotone = np.full(n, np.nan, dtype=float)
    fully_monotone[mask_has_valid] = (
        monotone_counts[mask_has_valid] == valid_counts[mask_has_valid]
    ).astype(float)

    total_possible_transitions = int(n * (n_levels - 1))
    total_valid_transitions = int(valid.sum())
    total_monotone_transitions = int(monotone.sum())
    total_reversal_transitions = int(reversal.sum())
    total_mixed_transitions = int(mixed_pair.sum())

    lineage_summary = {
        "n_cells": int(n),
        "n_ctmap_levels": int(n_levels),
        "n_possible_transitions": total_possible_transitions,
        "n_valid_transitions": total_valid_transitions,
        "lineage_valid_transition_fraction": _safe_fraction(
            total_valid_transitions, total_possible_transitions
        ),
        "lineage_monotone_transition_fraction": _safe_fraction(
            total_monotone_transitions, total_valid_transitions
        ),
        "lineage_reversal_transition_fraction": _safe_fraction(
            total_reversal_transitions, total_valid_transitions
        ),
        "lineage_mixed_transition_fraction": _safe_fraction(
            total_mixed_transitions, total_possible_transitions
        ),
        "mean_cell_lineage_monotonicity": _nanmean(cell_scores),
        "cell_fully_monotone_fraction": _nanmean(fully_monotone),
        "mixed_policy": mixed_policy,
    }

    result: Dict[str, Any] = {
        "lineage_summary": lineage_summary,
    }

    if return_per_leaf:
        leaf_col = ctmap_cols[0]

        per_cell = pd.DataFrame(
            {
                "ctmap_leaf_cluster": work[leaf_col].to_numpy(),
                "lineage_monotonicity": cell_scores,
                "lineage_fully_monotone": fully_monotone,
                "n_valid_transitions": valid_counts,
            }
        )

        lineage_by_leaf = (
            per_cell.groupby("ctmap_leaf_cluster", sort=False, dropna=False)
            .agg(
                n_cells=("ctmap_leaf_cluster", "size"),
                mean_lineage_monotonicity=("lineage_monotonicity", "mean"),
                fraction_fully_monotone=("lineage_fully_monotone", "mean"),
                median_valid_transitions=("n_valid_transitions", "median"),
            )
            .reset_index()
        )

        result["lineage_by_leaf"] = lineage_by_leaf

    return result


def infer_nested_gt_parent_maps(
    obs: pd.DataFrame,
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    na_label: str = "__NA__",
) -> Tuple[Dict[Tuple[str, str], Dict[Any, Any]], pd.DataFrame]:
    """
    Infer mappings between nested GT levels.

    Example:
        gt_fine X1 -> gt_medium Y1
        gt_medium Y1 -> gt_coarse Z1

    Since the GT labels are assumed nested, mapping purity should be near 1.
    This function still computes mapping purity as a sanity check.
    """
    gt_cols = tuple(gt_cols)
    work = _make_work_frame(obs, ctmap_cols=[], gt_cols=gt_cols, na_label=na_label)

    parent_maps: Dict[Tuple[str, str], Dict[Any, Any]] = {}
    rows = []

    for depth_idx in range(len(gt_cols) - 1):
        child_col = gt_cols[depth_idx]
        parent_col = gt_cols[depth_idx + 1]

        mapping: Dict[Any, Any] = {}

        grouped = work.groupby(child_col, sort=False, dropna=False).indices

        for child_label, pos in grouped.items():
            pos = np.asarray(pos, dtype=int)
            parent_label, purity, dominant_count = _dominant_label_and_purity(
                work.iloc[pos][parent_col]
            )

            mapping[child_label] = parent_label

            rows.append(
                {
                    "child_gt_level": child_col,
                    "parent_gt_level": parent_col,
                    "child_gt_label": child_label,
                    "dominant_parent_gt_label": parent_label,
                    "mapping_purity": purity,
                    "dominant_count": dominant_count,
                    "child_size": int(len(pos)),
                }
            )

        parent_maps[(child_col, parent_col)] = mapping

    return parent_maps, pd.DataFrame(rows)


def _map_gt_label_up(
    label: Any,
    from_depth: str,
    to_depth: str,
    gt_cols: Sequence[str],
    parent_maps: Dict[Tuple[str, str], Dict[Any, Any]],
) -> Optional[Any]:
    """
    Map a GT label upward through the GT hierarchy.

    Example:
        label X1 from gt_fine -> gt_coarse
        X1 -> Y1 -> Z1
    """
    gt_cols = tuple(gt_cols)

    if from_depth not in gt_cols or to_depth not in gt_cols:
        return None

    from_rank = gt_cols.index(from_depth)
    to_rank = gt_cols.index(to_depth)

    if from_rank == to_rank:
        return label

    # Cannot map downward without a child map.
    if from_rank > to_rank:
        return None

    current_label = label

    for rank in range(from_rank, to_rank):
        child_col = gt_cols[rank]
        parent_col = gt_cols[rank + 1]

        mapping = parent_maps.get((child_col, parent_col), {})
        current_label = mapping.get(current_label)

        if current_label is None:
            return None

    return current_label


def compute_premature_gt_boundary_crossing(
    obs: pd.DataFrame,
    ctmap_cols: Sequence[str],
    cluster_table: pd.DataFrame,
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    mixed_label: str = "mixed",
    na_label: str = "__NA__",
    only_same_child_depth: bool = True,
    weight_by: MergeWeightBy = "parent_size",
) -> Dict[str, Any]:
    """
    Evaluate CTMap merge transitions against the nested GT hierarchy.

    For each transition:
        CTMap finer level -> CTMap coarser level

    each coarser CTMap cluster is treated as a parent containing one or more
    child clusters from the previous finer CTMap level.

    A merge is considered consistent when child CTMap clusters assigned to a
    GT level share the same next-coarser GT parent.

    Example
    -------
    If child clusters are assigned to GT fine labels:
        X1, X2

    then they should share the same GT medium parent:
        parent(X1) == parent(X2)

    If not, CTMap has crossed a GT medium boundary at that merge.

    Returns
    -------
    dict with:
        merge_table
        merge_summary
        gt_parent_map_quality
    """
    ctmap_cols = tuple(ctmap_cols)
    gt_cols = tuple(gt_cols)

    if len(ctmap_cols) < 2:
        raise ValueError("At least two CTMap levels are required.")

    if weight_by not in {"event", "parent_size"}:
        raise ValueError("weight_by must be either 'event' or 'parent_size'.")

    work = _make_work_frame(
        obs,
        ctmap_cols=ctmap_cols,
        gt_cols=gt_cols,
        na_label=na_label,
    )

    parent_maps, gt_parent_map_quality = infer_nested_gt_parent_maps(
        obs,
        gt_cols=gt_cols,
        na_label=na_label,
    )

    cluster_info = cluster_table.set_index(["ctmap_level", "ctmap_cluster"])[
        [
            "assigned_gt_depth",
            "assigned_gt_label",
            "assigned_gt_purity",
            "size",
        ]
    ].to_dict(orient="index")

    gt_rank = {gt_col: idx for idx, gt_col in enumerate(gt_cols)}

    rows = []

    for transition_idx in range(len(ctmap_cols) - 1):
        child_ct_col = ctmap_cols[transition_idx]
        parent_ct_col = ctmap_cols[transition_idx + 1]

        grouped_parents = work.groupby(parent_ct_col, sort=False, dropna=False).indices

        for parent_cluster, parent_pos in grouped_parents.items():
            parent_pos = np.asarray(parent_pos, dtype=int)
            parent_size = int(len(parent_pos))

            child_counts = work.iloc[parent_pos][child_ct_col].value_counts(dropna=False)

            child_clusters = list(child_counts.index)
            n_child_clusters = len(child_clusters)

            if n_child_clusters <= 1:
                continue

            child_depths = []
            child_labels = []
            child_purities = []
            child_sizes_in_parent = []

            for child_cluster in child_clusters:
                info = cluster_info.get((child_ct_col, child_cluster), {})

                child_depths.append(info.get("assigned_gt_depth", mixed_label))
                child_labels.append(info.get("assigned_gt_label", None))
                child_purities.append(info.get("assigned_gt_purity", np.nan))
                child_sizes_in_parent.append(int(child_counts.loc[child_cluster]))

            known_child_mask = [
                (depth in gt_rank) and (label is not None) and (not pd.isna(label))
                for depth, label in zip(child_depths, child_labels)
            ]

            parent_info = cluster_info.get((parent_ct_col, parent_cluster), {})

            base_row: Dict[str, Any] = {
                "transition_index": int(transition_idx),
                "child_ctmap_level": child_ct_col,
                "parent_ctmap_level": parent_ct_col,
                "parent_ctmap_cluster": parent_cluster,
                "parent_size": parent_size,
                "n_child_clusters": int(n_child_clusters),
                "child_ctmap_clusters": "|".join(map(str, child_clusters)),
                "child_sizes_in_parent": "|".join(map(str, child_sizes_in_parent)),
                "child_assigned_gt_depths": "|".join(map(str, child_depths)),
                "child_assigned_gt_labels": "|".join(map(str, child_labels)),
                "child_assigned_gt_purities": "|".join(map(str, child_purities)),
                "parent_assigned_gt_depth": parent_info.get("assigned_gt_depth", mixed_label),
                "parent_assigned_gt_label": parent_info.get("assigned_gt_label", None),
                "parent_assigned_gt_purity": parent_info.get("assigned_gt_purity", np.nan),
            }

            if not all(known_child_mask):
                rows.append(
                    {
                        **base_row,
                        "evaluable": False,
                        "is_violation": False,
                        "status": "unknown_or_mixed_child_assignment",
                        "expected_shared_gt_parent_level": None,
                        "child_gt_parent_labels": None,
                        "weight": parent_size if weight_by == "parent_size" else 1.0,
                    }
                )
                continue

            unique_depths = list(dict.fromkeys(child_depths))

            if only_same_child_depth and len(unique_depths) > 1:
                rows.append(
                    {
                        **base_row,
                        "evaluable": False,
                        "is_violation": False,
                        "status": "children_have_different_assigned_gt_depths",
                        "expected_shared_gt_parent_level": None,
                        "child_gt_parent_labels": None,
                        "weight": parent_size if weight_by == "parent_size" else 1.0,
                    }
                )
                continue

            # Use the deepest child GT depth as the merge reference.
            # Example:
            #   fine-like children should share a medium parent.
            #   medium-like children should share a coarse parent.
            child_depth_ranks = [gt_rank[d] for d in child_depths]
            reference_rank = min(child_depth_ranks)
            expected_parent_rank = reference_rank + 1

            if expected_parent_rank >= len(gt_cols):
                rows.append(
                    {
                        **base_row,
                        "evaluable": False,
                        "is_violation": False,
                        "status": "children_already_at_coarsest_gt_depth",
                        "expected_shared_gt_parent_level": None,
                        "child_gt_parent_labels": None,
                        "weight": parent_size if weight_by == "parent_size" else 1.0,
                    }
                )
                continue

            expected_parent_depth = gt_cols[expected_parent_rank]

            child_parent_labels = []
            for child_depth, child_label in zip(child_depths, child_labels):
                mapped_label = _map_gt_label_up(
                    label=child_label,
                    from_depth=child_depth,
                    to_depth=expected_parent_depth,
                    gt_cols=gt_cols,
                    parent_maps=parent_maps,
                )
                child_parent_labels.append(mapped_label)

            if any(label is None for label in child_parent_labels):
                rows.append(
                    {
                        **base_row,
                        "evaluable": False,
                        "is_violation": False,
                        "status": "could_not_map_child_labels_to_expected_gt_parent",
                        "expected_shared_gt_parent_level": expected_parent_depth,
                        "child_gt_parent_labels": "|".join(map(str, child_parent_labels)),
                        "weight": parent_size if weight_by == "parent_size" else 1.0,
                    }
                )
                continue

            unique_child_parent_labels = set(child_parent_labels)
            is_violation = len(unique_child_parent_labels) > 1

            rows.append(
                {
                    **base_row,
                    "evaluable": True,
                    "is_violation": bool(is_violation),
                    "status": "crosses_gt_parent_boundary"
                    if is_violation
                    else "within_gt_parent_boundary",
                    "expected_shared_gt_parent_level": expected_parent_depth,
                    "child_gt_parent_labels": "|".join(map(str, child_parent_labels)),
                    "weight": parent_size if weight_by == "parent_size" else 1.0,
                }
            )

    merge_table = pd.DataFrame(rows)

    if merge_table.empty:
        merge_summary = {
            "n_merge_events": 0,
            "n_evaluable_merge_events": 0,
            "premature_boundary_crossing_rate": np.nan,
            "weighted_premature_boundary_crossing_rate": np.nan,
            "non_evaluable_merge_event_fraction": np.nan,
            "weight_by": weight_by,
            "only_same_child_depth": only_same_child_depth,
        }

        return {
            "merge_table": merge_table,
            "merge_summary": merge_summary,
            "gt_parent_map_quality": gt_parent_map_quality,
        }

    evaluable = merge_table["evaluable"].astype(bool)
    n_events = int(len(merge_table))
    n_evaluable = int(evaluable.sum())

    if n_evaluable > 0:
        eval_table = merge_table.loc[evaluable].copy()
        weights = eval_table["weight"].astype(float).to_numpy()
        violations = eval_table["is_violation"].astype(float).to_numpy()

        premature_rate = float(violations.mean())
        weighted_premature_rate = _safe_fraction(
            float(np.sum(weights * violations)), float(np.sum(weights))
        )
    else:
        premature_rate = np.nan
        weighted_premature_rate = np.nan

    merge_summary = {
        "n_merge_events": n_events,
        "n_evaluable_merge_events": n_evaluable,
        "premature_boundary_crossing_rate": premature_rate,
        "weighted_premature_boundary_crossing_rate": weighted_premature_rate,
        "non_evaluable_merge_event_fraction": _safe_fraction(
            n_events - n_evaluable, n_events
        ),
        "weight_by": weight_by,
        "only_same_child_depth": only_same_child_depth,
    }

    return {
        "merge_table": merge_table,
        "merge_summary": merge_summary,
        "gt_parent_map_quality": gt_parent_map_quality,
    }


def compute_gt_hierarchy_consistency(
    obs: pd.DataFrame,
    ctmap_cols: Sequence[str],
    gt_cols: Sequence[str] = ("gt_fine", "gt_medium", "gt_coarse"),
    purity_threshold: float = 0.8,
    mixed_label: str = "mixed",
    na_label: str = "__NA__",
    mixed_policy: MixedPolicy = "ignore",
    only_same_child_depth_for_merges: bool = True,
    merge_weight_by: MergeWeightBy = "parent_size",
    return_per_leaf: bool = True,
) -> Dict[str, Any]:
    """
    Full CTMap-vs-nested-GT hierarchy consistency evaluation.

    This combines three related analyses:

    1. Node GT-depth assignment
       For each CTMap cluster at each CTMap level, assign the deepest GT level
       for which the cluster is sufficiently pure.

    2. Lineage monotonicity
       For each cell, track its CTMap cluster from fine -> coarse and ask whether
       the assigned GT depth moves monotonically from fine -> medium -> coarse.

    3. Premature GT-boundary crossing
       For each CTMap merge transition, ask whether child CTMap clusters share
       the expected next-coarser GT parent.

    Parameters
    ----------
    obs
        DataFrame with one row per cell/spot.
    ctmap_cols
        CTMap columns ordered from fine -> coarse.
        Example: ["ctmap_k25", "ctmap_k24", ..., "ctmap_k2"].
    gt_cols
        GT columns ordered from fine -> coarse.
        Example: ("gt_fine", "gt_medium", "gt_coarse").
    purity_threshold
        Dominant-label fraction required for a CTMap node to be assigned to a GT level.
    mixed_policy
        How lineage monotonicity treats mixed CTMap nodes.
    only_same_child_depth_for_merges
        If True, premature-boundary checks are only evaluated when child CTMap
        clusters are assigned to the same GT depth.
    merge_weight_by
        "parent_size" weights merge violations by the number of cells in the
        coarser CTMap parent. "event" weights every merge event equally.

    Returns
    -------
    dict with:
        cluster_purity
        depth_summary_cluster_weighted
        depth_summary_cell_weighted
        lineage_summary
        lineage_by_leaf, optional
        merge_table
        merge_summary
        gt_parent_map_quality
    """
    ctmap_cols = _column_names(ctmap_cols, "ctmap_cols")
    gt_cols = _column_names(gt_cols, "gt_cols")

    cluster_table = cluster_gt_purity_table(
        obs=obs,
        ctmap_cols=ctmap_cols,
        gt_cols=gt_cols,
        purity_threshold=purity_threshold,
        mixed_label=mixed_label,
        na_label=na_label,
    )

    return _hierarchy_summary(
        obs,
        ctmap_cols,
        gt_cols,
        cluster_table,
        mixed_label,
        mixed_policy,
        na_label,
        return_per_leaf,
        only_same_child_depth_for_merges,
        merge_weight_by,
    )


def compute_gt_hierarchy_consistency_dice(
    obs,
    ctmap_cols,
    gt_cols=("substructure", "structure", "division", "category"),
    min_dice=0.15,
    min_ctmap_overlap=0.0,
    min_gt_overlap=0.0,
    mixed_label="mixed",
    na_label="__NA__",
    mixed_policy="ignore",
    only_same_child_depth_for_merges=True,
    merge_weight_by="parent_size",
    return_per_leaf=True,
):
    """Evaluate lineage and boundary consistency using Dice-based reference assignments."""
    ctmap_cols = _column_names(ctmap_cols, "ctmap_cols")
    gt_cols = _column_names(gt_cols, "gt_cols")
    cluster_table = cluster_gt_dice_table(
        obs=obs,
        ctmap_cols=ctmap_cols,
        gt_cols=gt_cols,
        min_dice=min_dice,
        min_ctmap_overlap=min_ctmap_overlap,
        min_gt_overlap=min_gt_overlap,
        mixed_label=mixed_label,
        na_label=na_label,
    )

    result = _hierarchy_summary(
        obs,
        ctmap_cols,
        gt_cols,
        cluster_table,
        mixed_label,
        mixed_policy,
        na_label,
        return_per_leaf,
        only_same_child_depth_for_merges,
        merge_weight_by,
    )
    result["cluster_dice"] = cluster_table
    result["assignment_method"] = "dice"
    result["assignment_params"] = {
        "min_dice": float(min_dice),
        "min_ctmap_overlap": float(min_ctmap_overlap),
        "min_gt_overlap": float(min_gt_overlap),
    }
    return result


def _hierarchy_summary(
    obs,
    ctmap_cols,
    gt_cols,
    cluster_table,
    mixed_label,
    mixed_policy,
    na_label,
    return_per_leaf,
    only_same_child_depth_for_merges,
    merge_weight_by,
):
    """Summarize a purity-based or Dice-based assignment using the same checks."""
    cluster_weighted, cell_weighted = summarize_gt_depth_assignments(
        cluster_table=cluster_table,
        gt_cols=gt_cols,
        mixed_label=mixed_label,
        size_col="size",
    )

    lineage_result = compute_lineage_monotonicity(
        obs=obs,
        ctmap_cols=ctmap_cols,
        cluster_table=cluster_table,
        gt_cols=gt_cols,
        mixed_label=mixed_label,
        mixed_policy=mixed_policy,
        na_label=na_label,
        return_per_leaf=return_per_leaf,
    )

    merge_result = compute_premature_gt_boundary_crossing(
        obs=obs,
        ctmap_cols=ctmap_cols,
        cluster_table=cluster_table,
        gt_cols=gt_cols,
        mixed_label=mixed_label,
        na_label=na_label,
        only_same_child_depth=only_same_child_depth_for_merges,
        weight_by=merge_weight_by,
    )

    result: Dict[str, Any] = {
        "cluster_purity": cluster_table,
        "depth_summary_cluster_weighted": cluster_weighted,
        "depth_summary_cell_weighted": cell_weighted,
        "lineage_summary": lineage_result["lineage_summary"],
        "merge_table": merge_result["merge_table"],
        "merge_summary": merge_result["merge_summary"],
        "gt_parent_map_quality": merge_result["gt_parent_map_quality"],
    }

    if return_per_leaf:
        result["lineage_by_leaf"] = lineage_result["lineage_by_leaf"]

    return result


def rooted_rf_distance(inferred, reference, *, inferred_labels, reference_labels):
    """Count clades unique to either of two rooted binary linkage matrices.

    Supply the same set of distinct names in the original leaf order of each
    linkage, after one-to-one matching. This is the unscaled topological
    distance. Neither branch lengths nor within-region assignment errors
    enter the calculation. Missing and unmatched leaves are errors.
    """
    from scipy.cluster.hierarchy import is_valid_linkage

    def clades(tree, labels):
        names = pd.Index(labels)
        if len(names) < 1 or names.hasnans or not names.is_unique:
            raise ValueError("Provide unique, complete leaf names")
        a = np.asarray(tree, dtype=float)
        n = len(names)
        if a.shape != (n - 1, 4) or not np.isfinite(a).all():
            raise ValueError("Expected one fewer linkage row than leaf names")
        if n > 1:
            is_valid_linkage(a, throw=True)
        if not np.equal(a[:, :2], np.floor(a[:, :2])).all():
            raise ValueError("Linkage child indices must be integers")
        active = {i: frozenset([name]) for i, name in enumerate(names)}
        groups = set()
        for i, (left, right, _, _) in enumerate(a):
            group = active.pop(int(left)) | active.pop(int(right))
            active[n + i] = group
            if len(group) < n:
                groups.add(group)
        return set(names), groups

    first, a = clades(inferred, inferred_labels)
    second, b = clades(reference, reference_labels)
    if first != second:
        raise ValueError("Trees must have the same matched leaf names")
    return len(a.symmetric_difference(b))
