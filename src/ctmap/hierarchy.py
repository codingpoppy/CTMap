from __future__ import annotations

import heapq
from typing import Any, Callable, Dict, Optional, Sequence
import pandas as pd

import numpy as np


def jensen_shannon_divergence(p, q):
    """
    Jensen–Shannon divergence between two non-negative vectors p and q.

    p, q: 1D numpy arrays (can be counts; will be normalized internally).

    Returns
    -------
    jsd : float
        Jensen–Shannon divergence (>= 0). Base 2 gives a range of [0, 1].
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    # Normalize to probability distributions
    p_sum = p.sum()
    q_sum = q.sum()
    if p_sum == 0 and q_sum == 0:
        return 0.0
    if p_sum == 0:
        p = np.zeros_like(p)
    else:
        p = p / p_sum
    if q_sum == 0:
        q = np.zeros_like(q)
    else:
        q = q / q_sum

    m = 0.5 * (p + q)

    # Helper: KL divergence with safe handling of zeros
    def _kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / b[mask]))

    kl_pm = _kl(p, m)
    kl_qm = _kl(q, m)

    jsd = 0.5 * (kl_pm + kl_qm)

    return jsd / np.log(2)


def custom_js_linkage(
    data,
    adjust_height=True,
    return_distance_matrix=True,
):
    """
    Hierarchical clustering linkage using Jensen–Shannon divergence
    between multinomial distributions (rows of `data`).

    Parameters
    ----------
    data : array-like, shape (N, M)
        Each row i is a multinomial count vector y_i over M categories.
    adjust_height : bool, default True
        Replace decreasing merge heights by their cumulative maximum so the
        returned linkage is a valid monotone dendrogram for plotting/cutting.
    return_distance_matrix : bool, default True
        If True, return the original leaf-by-leaf Jensen--Shannon distance
        matrix together with the linkage matrix.

    Returns
    -------
    Linkage rows with the two child indices, merge height and number of
    leaves. The optional distance matrix follows the order of input rows.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError(f"data must be a 2D array of shape (N, M); got shape {data.shape}.")
    if data.shape[0] == 0:
        raise ValueError("data must contain at least one row.")
    if data.shape[1] == 0:
        raise ValueError("data must contain at least one category column.")
    if not np.all(np.isfinite(data)):
        raise ValueError("data contains NaN or infinite values.")
    if np.any(data < 0):
        raise ValueError("data must contain non-negative counts or weights.")

    N = data.shape[0]

    # Initially, each sample is its own cluster
    clusters = {i: [i] for i in range(N)}  # cluster_id -> list of member indices
    cluster_counts = {i: data[i].copy() for i in range(N)}  # cluster_id -> aggregated counts

    heap = []  # (distance, i, j)
    distance_matrix = np.zeros((N, N), dtype=float)

    # Precompute all pairwise distances between initial singleton clusters
    for i in range(N):
        for j in range(i + 1, N):
            dist = jensen_shannon_divergence(cluster_counts[i], cluster_counts[j])
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
            heapq.heappush(heap, (dist, i, j))

    current_cluster_id = N
    linkage_matrix = []

    # Agglomerate until one cluster remains
    while len(clusters) > 1:
        # Find closest valid clusters
        while True:
            dist, i, j = heapq.heappop(heap)
            if i in clusters and j in clusters:
                break  # i and j are still active clusters

        # Merge i and j into new cluster
        members_i = clusters.pop(i)
        members_j = clusters.pop(j)
        new_members = members_i + members_j

        # Aggregate counts for the new cluster
        new_counts = cluster_counts.pop(i) + cluster_counts.pop(j)
        clusters[current_cluster_id] = new_members
        cluster_counts[current_cluster_id] = new_counts

        # Record linkage: [id1, id2, distance, size]
        linkage_matrix.append([i, j, dist, len(new_members)])

        # Update distances from new cluster to all others
        for k in clusters:
            if k == current_cluster_id:
                continue
            dist_k = jensen_shannon_divergence(
                cluster_counts[current_cluster_id], cluster_counts[k]
            )
            heapq.heappush(heap, (dist_k, current_cluster_id, k))

        current_cluster_id += 1

    linkage_matrix = np.asarray(linkage_matrix, dtype=float).reshape(-1, 4)
    if adjust_height and linkage_matrix.shape[0] > 0:
        linkage_matrix[:, 2] = np.maximum.accumulate(linkage_matrix[:, 2])

    if return_distance_matrix:
        return linkage_matrix, distance_matrix
    return linkage_matrix


def cut_tree(tree, leaf_indices, k):
    """Cut by merge order. The more populous child inherits its parent's label."""
    n = len(tree) + 1
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= n
    ):
        raise ValueError(f"k must be an integer between 1 and {n}")
    sizes = np.zeros(2 * n - 1, dtype=np.int64)
    sizes[:n] = np.bincount(leaf_indices, minlength=n)
    for row, (i, j, *_) in enumerate(tree):
        sizes[n + row] = sizes[int(i)] + sizes[int(j)]
    labels = np.zeros_like(sizes)
    labels[-1] = 1
    for level, row in enumerate(range(n - 2, -1, -1), 2):
        i, j = map(int, tree[row, :2])
        if sizes[i] < sizes[j]:
            i, j = j, i
        labels[i] = labels[n + row]
        labels[j] = level if level <= k else labels[n + row]
    return labels[leaf_indices]


def dynamic_tree_cut(
    linkage_matrix: np.ndarray,
    distance_matrix: np.ndarray,
    count_profiles: np.ndarray,
    *,
    leaf_labels: Optional[Sequence[Any]] = None,
    min_cluster_size: int = 2,
    deep_split: int = 2,
    cut_height: Optional[float] = None,
    alpha: Optional[float] = 1.1,
    above_threshold_action: str = "new_group",
    respect_small_clusters: bool = True,
    jsd_function: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    tie_rtol: float = 1e-10,
    tie_atol: float = 1e-12,
) -> Dict[str, Any]:
    """Run the complete CTMap dynamic-cut and pooled-profile pipeline.

    Parameters
    ----------
    linkage_matrix
        SciPy linkage matrix of shape ``(n_leaves - 1, 4)``.
    distance_matrix
        Symmetric leaf-by-leaf distance matrix in the same leaf order as the
        linkage matrix. This is supplied to ``dynamicTreeCut.cutreeHybrid``.
    count_profiles
        Raw nonnegative cell-type counts with shape
        ``(n_leaves, n_cell_types)``. Rows must use the linkage leaf order.
        Raw counts are required so merged-group profiles can be pooled by
        summation before normalization.
    leaf_labels
        Optional names in linkage leaf order. When supplied, diagnostics
        contain both leaf indices and labels.
    min_cluster_size, deep_split, cut_height
        Parameters for the branch-detection stage of Dynamic Tree Cut.
    alpha
        Multiplier for the global JSD threshold. If ``r_C`` is the maximum
        leave-one-out JSD within established group ``C``, the threshold is
        ``alpha * mean_C(r_C)``. Set ``None`` to disable thresholding and
        assign every unresolved unit to its best dendrogram-local group.
    above_threshold_action
        ``"new_group"`` gives each rejected singleton a new cluster and keeps
        each rejected positive-``smallLabel`` branch together as one new
        cluster. ``"assign_local"`` assigns the unit to its best local group
        and flags it as low confidence. ``"standalone"`` is accepted as an
        alias for ``"new_group"``.
    respect_small_clusters
        If true, unresolved leaves sharing a positive Dynamic Tree Cut
        ``smallLabel`` are pooled and assigned together. If false, unresolved
        leaves are processed individually.
    jsd_function
        Optional function accepting two nonnegative count vectors and
        returning a nonnegative scalar. The default is base-2 JSD, bounded by
        1. It returns divergence, not its square root.

    Returns
    -------
    dict
        ``final_labels``
            Complete labels after pooled-profile assignment.
        ``core_labels``
            Labels returned by Dynamic Tree Cut before custom assignment;
            zero denotes unresolved leaves.
        ``small_labels``
            The package's original ``smallLabels`` array.
        ``group_radii``
            Mapping from established group ID to its leave-one-out radius.
        ``global_mean_radius`` and ``jsd_threshold``
            Calibration values used for thresholding. ``jsd_threshold`` is
            ``None`` when ``alpha=None``.
        ``assignment_details``
            One diagnostic record per unresolved singleton or small branch.

    Notes
    -----
    The original Dynamic Tree Cut PAM stage is intentionally disabled. This
    function does not recompute the linkage matrix or update established group
    profiles sequentially; all core profiles and radii are frozen before
    unresolved leaves are processed.
    """

    from scipy.cluster.hierarchy import cophenet, is_valid_linkage
    from scipy.spatial.distance import squareform

    try:
        from dynamicTreeCut import cutreeHybrid
    except ImportError as exc:
        raise ImportError(
            "Dynamic cutting requires the optional dynamicTreeCut package. "
            "Install ctmap[dynamic] to use this feature."
        ) from exc

    linkage = np.asarray(linkage_matrix, dtype=float)
    distances = np.asarray(distance_matrix, dtype=float)
    counts = np.asarray(count_profiles, dtype=float)

    if linkage.ndim != 2 or linkage.shape[1] != 4 or linkage.shape[0] < 1:
        raise ValueError(
            f"linkage_matrix must have shape (n_leaves - 1, 4); received {linkage.shape}."
        )
    if not np.isfinite(linkage).all():
        raise ValueError("The linkage matrix must be finite")
    is_valid_linkage(linkage, throw=True, name="linkage_matrix")
    n_leaves = linkage.shape[0] + 1

    if distances.shape != (n_leaves, n_leaves):
        raise ValueError(
            "distance_matrix must have shape "
            f"{(n_leaves, n_leaves)}; received {distances.shape}."
        )
    if not np.all(np.isfinite(distances)) or np.any(distances < -1e-12):
        raise ValueError("distance_matrix must contain finite nonnegative values.")
    if not np.allclose(distances, distances.T, rtol=0.0, atol=1e-10):
        raise ValueError("distance_matrix must be symmetric.")
    if not np.allclose(np.diag(distances), 0.0, rtol=0.0, atol=1e-10):
        raise ValueError("distance_matrix diagonal must be zero.")

    if counts.ndim != 2 or counts.shape[0] != n_leaves or counts.shape[1] == 0:
        raise ValueError(
            "count_profiles must have shape "
            f"({n_leaves}, n_cell_types); received {counts.shape}."
        )
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("count_profiles must contain finite nonnegative values.")
    if np.any(counts.sum(axis=1) <= 0):
        raise ValueError("Every count-profile row must have positive total mass.")

    if leaf_labels is None:
        labels_for_details = list(range(n_leaves))
    else:
        if len(leaf_labels) != n_leaves:
            raise ValueError("leaf_labels must contain exactly one label per leaf.")
        labels_for_details = list(leaf_labels)

    if isinstance(min_cluster_size, bool) or not isinstance(
        min_cluster_size, (int, np.integer)
    ):
        raise ValueError("min_cluster_size must be an integer.")
    if not 2 <= int(min_cluster_size) <= n_leaves:
        raise ValueError(f"min_cluster_size must be between 2 and {n_leaves}.")
    if (
        isinstance(deep_split, bool)
        or not isinstance(deep_split, (int, np.integer))
        or not 0 <= int(deep_split) <= 4
    ):
        raise ValueError("deep_split must be an integer from 0 through 4.")
    if cut_height is not None and (not np.isfinite(cut_height) or cut_height < 0):
        raise ValueError("cut_height must be None or a finite nonnegative scalar.")
    if alpha is not None and (not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be None or a finite positive scalar.")

    if not all(np.isfinite(x) and x >= 0 for x in (tie_rtol, tie_atol)):
        raise ValueError("Tie tolerances must be finite and nonnegative")
    action = "new_group" if above_threshold_action == "standalone" else above_threshold_action
    if action not in {"new_group", "assign_local"}:
        raise ValueError(
            "above_threshold_action must be 'new_group', 'standalone', or 'assign_local'."
        )

    cut_result = cutreeHybrid(
        linkage,
        distances,
        cutHeight=cut_height,
        minClusterSize=int(min_cluster_size),
        deepSplit=int(deep_split),
        pamStage=False,
        pamRespectsDendro=True,
        useMedoids=False,
        maxPamDist=None,
        respectSmallClusters=True,
        verbose=0,
    )

    if isinstance(cut_result, dict):
        core_labels = np.asarray(cut_result["labels"], dtype=int)
        small_labels = np.asarray(
            cut_result.get("smallLabels", np.zeros(n_leaves, dtype=int)),
            dtype=int,
        )
    else:
        core_labels = np.asarray(cut_result, dtype=int)
        small_labels = np.zeros(n_leaves, dtype=int)

    if core_labels.shape != (n_leaves,):
        raise RuntimeError(
            f"dynamicTreeCut returned an unexpected labels shape: {core_labels.shape}."
        )
    if small_labels.shape != (n_leaves,):
        raise RuntimeError(
            f"dynamicTreeCut returned an unexpected smallLabels shape: {small_labels.shape}."
        )
    if np.any(core_labels < 0) or np.any(small_labels < 0):
        raise RuntimeError("dynamicTreeCut returned negative labels.")

    def base2_jsd(left: np.ndarray, right: np.ndarray) -> float:
        left = np.asarray(left, dtype=float)
        right = np.asarray(right, dtype=float)
        left = left / left.sum()
        right = right / right.sum()
        midpoint = 0.5 * (left + right)

        def kl_divergence(x: np.ndarray, y: np.ndarray) -> float:
            keep = x > 0
            return float(np.sum(x[keep] * np.log2(x[keep] / y[keep])))

        return 0.5 * kl_divergence(left, midpoint) + 0.5 * kl_divergence(right, midpoint)

    divergence = base2_jsd if jsd_function is None else jsd_function

    def checked_jsd(left: np.ndarray, right: np.ndarray) -> float:
        value = float(divergence(left, right))
        if jsd_function is None and -1e-12 <= value < 0:
            return 0.0
        if not np.isfinite(value) or value < 0:
            raise ValueError("jsd_function must return a finite nonnegative scalar.")
        return value

    group_ids = np.sort(np.unique(core_labels[core_labels > 0]))
    if group_ids.size == 0:
        raise ValueError(
            "Dynamic Tree Cut found no established positive-label group, so "
            "unresolved leaves cannot be assigned."
        )

    group_members = {int(group): np.flatnonzero(core_labels == group) for group in group_ids}
    group_profiles = {
        int(group): counts[members].sum(axis=0) for group, members in group_members.items()
    }

    group_radii: Dict[int, float] = {}
    for group in group_ids:
        group = int(group)
        members = group_members[group]
        pooled = group_profiles[group]
        leave_one_out_scores = []
        for leaf_index in members:
            remainder = pooled - counts[int(leaf_index)]
            if remainder.sum() > 0:
                leave_one_out_scores.append(checked_jsd(counts[int(leaf_index)], remainder))
        group_radii[group] = (
            float(max(leave_one_out_scores)) if leave_one_out_scores else np.nan
        )

    finite_radii = [radius for radius in group_radii.values() if np.isfinite(radius)]
    global_mean_radius = float(np.mean(finite_radii)) if finite_radii else np.nan
    if alpha is not None and not np.isfinite(global_mean_radius):
        raise ValueError(
            "Cannot calculate the global JSD threshold because no established "
            "group contains at least two leaves."
        )
    jsd_threshold = float(alpha * global_mean_radius) if alpha is not None else None

    unresolved = np.flatnonzero(core_labels == 0)
    final_labels = core_labels.copy()
    assignment_details = []

    if unresolved.size:
        assignment_small_labels = (
            small_labels if respect_small_clusters else np.zeros(n_leaves, dtype=int)
        )

        units = []
        for small_id in np.sort(np.unique(assignment_small_labels[unresolved])):
            if small_id > 0:
                members = unresolved[assignment_small_labels[unresolved] == small_id]
                units.append((int(small_id), members))

        grouped = (
            np.concatenate([members for _, members in units])
            if units
            else np.array([], dtype=int)
        )
        remaining = np.setdiff1d(unresolved, grouped, assume_unique=False)
        units.extend((None, np.array([leaf], dtype=int)) for leaf in remaining)
        units.sort(key=lambda item: int(np.min(item[1])))

        cophenetic = squareform(cophenet(linkage))
        next_new_group = int(group_ids.max()) + 1

        for small_id, unit in units:
            tree_distances = {
                int(group): float(np.min(cophenetic[np.ix_(unit, group_members[int(group)])]))
                for group in group_ids
            }
            nearest_tree_distance = min(tree_distances.values())
            candidates = [
                group
                for group, distance in tree_distances.items()
                if np.isclose(
                    distance,
                    nearest_tree_distance,
                    rtol=tie_rtol,
                    atol=tie_atol,
                )
            ]

            unit_profile = counts[unit].sum(axis=0)
            candidate_jsd = {
                int(group): checked_jsd(unit_profile, group_profiles[int(group)])
                for group in candidates
            }
            best_group = min(
                candidates,
                key=lambda group: (candidate_jsd[int(group)], int(group)),
            )
            best_jsd = candidate_jsd[int(best_group)]
            within_threshold = jsd_threshold is None or best_jsd <= jsd_threshold + tie_atol

            if within_threshold:
                assigned_label = int(best_group)
                status = "accepted_existing"
            elif action == "assign_local":
                assigned_label = int(best_group)
                status = "above_threshold_assigned_local"
            else:
                assigned_label = next_new_group
                status = "rejected_new_group" if len(unit) > 1 else "rejected_singleton"
                next_new_group += 1

            final_labels[unit] = assigned_label
            assignment_details.append(
                {
                    "leaf_indices": unit.tolist(),
                    "leaf_labels": [labels_for_details[int(index)] for index in unit],
                    "small_label": small_id,
                    "candidate_labels": [int(group) for group in candidates],
                    "candidate_tree_distances": tree_distances,
                    "nearest_tree_distance": nearest_tree_distance,
                    "candidate_jsd": candidate_jsd,
                    "best_existing_candidate": int(best_group),
                    "assigned_label": int(assigned_label),
                    "assignment_jsd": best_jsd,
                    "candidate_group_radius": group_radii[int(best_group)],
                    "global_mean_radius": global_mean_radius,
                    "alpha": alpha,
                    "jsd_threshold": jsd_threshold,
                    "within_threshold": bool(within_threshold),
                    "assignment_status": status,
                }
            )

    return {
        "final_labels": final_labels,
        "core_labels": core_labels,
        "small_labels": small_labels,
        "group_radii": group_radii,
        "global_mean_radius": global_mean_radius,
        "jsd_threshold": jsd_threshold,
        "assignment_details": assignment_details,
        "parameters": {
            "min_cluster_size": int(min_cluster_size),
            "deep_split": int(deep_split),
            "cut_height": cut_height,
            "alpha": alpha,
            "above_threshold_action": action,
            "respect_small_clusters": bool(respect_small_clusters),
        },
    }


def validate_hierarchy_columns(df, base_col, K, raise_on_fail=True, *, check_nesting=True):
    """Check coverage, domain counts and nesting across all fixed cuts.

    Use base_col="CTMap_leaf" for CTMap_leaf_k1, ... or "" for k1, k2, ...
    A finer group must have a single parent in the next coarser cut.
    The post hoc dynamic labels are not part of this sequence.
    """
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or K < 1:
        raise ValueError("K must be a positive integer")
    if not df.columns.is_unique:
        raise ValueError("Duplicate column names in the hierarchy table")
    prefix = f"{base_col}_" if base_col else ""
    rows = []
    for k in range(K, 0, -1):
        key = f"{prefix}k{k}"
        observed = missing = np.nan
        nested = None
        valid = False
        if key in df.columns:
            current = df[key]
            observed = int(current.nunique())
            missing = int(current.isna().sum())
            valid = observed == k and missing == 0
            if check_nesting and k > 1:
                coarse = f"{prefix}k{k - 1}"
                nested = False
                if coarse in df.columns and not missing and not df[coarse].isna().any():
                    nested = bool(
                        df[coarse]
                        .groupby(current, observed=True, sort=False)
                        .nunique()
                        .eq(1)
                        .all()
                    )
                valid = valid and nested
        rows.append(
            dict(
                k=k,
                column=key,
                observed_nunique=observed,
                expected=k,
                missing=missing,
                nested=nested,
                ok=valid,
            )
        )
    report = pd.DataFrame(rows)
    if raise_on_fail and not report.ok.all():
        bad = report.loc[~report.ok, "column"].tolist()
        raise ValueError(f"Hierarchy validation failed for {bad}")
    return report
