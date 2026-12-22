"""Rooted Robinson–Foulds recovery against the five-domain simulation design.

The four output fields and the leaf assignment rule follow ctmap_rf(3).py.
CTMap uses its saved linkage. Novae uses the subtree on its five observed
domains, reconstructed from nested cuts of the same inference.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _labels(series, name, ids=None):
    if not isinstance(series, pd.Series) or series.empty:
        raise ValueError(f"{name} needs a nonempty Series indexed by cell ID")
    if series.index.hasnans or series.isna().any():
        raise ValueError(f"{name} contains missing cell IDs or labels")
    s = series.astype(str).copy()
    s.index = s.index.astype(str)
    if not s.index.is_unique or (s.index == "").any() or s.eq("").any():
        raise ValueError(f"{name} has duplicate or empty cell IDs or empty labels")
    if ids is not None:
        if len(s) != len(ids) or not ids.isin(s.index).all():
            raise ValueError(f"{name} has a different cell set")
        s = s.reindex(ids)
    return s


def _cut_clades(partitions, name, ids=None):
    """Represent a rooted topology by its nontrivial, non-root leaf subsets."""
    missing = sorted({2, 3, 4, 5} - set(partitions))
    if missing:
        raise ValueError(f"{name} is missing hierarchy cuts for k={missing}")
    finest = _labels(partitions[5], f"{name} k=5", ids)
    if finest.nunique() != 5:
        raise ValueError(f"{name} k=5 does not have five observed domains")
    finer = finest
    clades = set()
    for k in (4, 3, 2):
        coarse = _labels(partitions[k], f"{name} k={k}", finest.index)
        if coarse.nunique() != k:
            raise ValueError(f"{name} k={k} does not have {k} observed domains")
        if (coarse.groupby(finer, sort=False).nunique() != 1).any():
            raise ValueError(f"{name} hierarchy is not nested across k={k+1} and k={k}")
        for _, members in finest.groupby(coarse, sort=False):
            clade = frozenset(members.unique())
            if len(clade) > 1:
                clades.add(clade)
        finer = coarse
    return finest, clades


def _linkage_clades(linkage, leaf_order, leaves):
    """Read topology by linkage row order and the original component IDs."""
    order = [str(label) for label in leaf_order]
    size = len(order)
    if len(set(order)) != size or set(order) != set(leaves):
        raise ValueError("The saved cluster_order and observed CTMap_leaf IDs disagree")
    matrix = np.asarray(linkage, dtype=float)
    if matrix.shape != (size - 1, 4):
        raise ValueError("The saved linkage shape and cluster_order disagree")

    active = {i: frozenset([label]) for i, label in enumerate(order)}
    clades = set()
    for row, (left, right, _, count) in enumerate(matrix):
        if not (left.is_integer() and right.is_integer()) or left == right:
            raise ValueError(f"Invalid children in linkage row {row}")
        left, right = int(left), int(right)
        if left not in active or right not in active:
            raise ValueError(f"Reused or nonexistent child in linkage row {row}")
        merged = active.pop(left) | active.pop(right)
        if count != len(merged):
            raise ValueError(f"Incorrect leaf count in linkage row {row}")
        active[size + row] = merged
        if len(merged) < size:
            clades.add(merged)
    return clades


def _leaf_mapping(reference, prediction):
    """Match the CTMap utility's default Jaccard threshold and assignment."""
    # The original utility orders all-numeric labels numerically before
    # Hungarian matching. This matters when several assignments tie.
    def ordered(labels):
        return sorted(labels, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))

    rows = ordered(prediction.unique())
    cols = ordered(reference.unique())
    if len(rows) != len(cols):
        return None
    counts = pd.crosstab(prediction, reference).loc[rows, cols].to_numpy()
    union = counts.sum(axis=1)[:, None] + counts.sum(axis=0) - counts
    jaccard = counts / union
    valid = jaccard >= 0.05
    i, j = linear_sum_assignment(-np.where(valid, jaccard, -1.0))
    if not valid[i, j].all():
        return None
    return {rows[a]: cols[b] for a, b in zip(i, j)}


def hierarchy_score(truth_by_k, pred_by_k, *, linkage=None, leaf_order=None):
    """Score one saved fit. Each partition is a pandas Series indexed by cell ID.

    truth_by_k always contains k=5,4,3,2. For CTMap, pred_by_k[5] holds
    CTMap_leaf and the two keyword arguments hold results['tree'] and
    results['cluster_order']. For Novae, pred_by_k contains all four cuts
    from one inference. Missing or inconsistent artifacts raise ValueError.
    An unmatchable native leaf set is scored as one_to_one=False, matched=0
    and undefined distances, as in the original RF script.
    """
    truth, true_clades = _cut_clades(truth_by_k, "Ground truth")
    if (linkage is None) != (leaf_order is None):
        raise ValueError("Supply both linkage and leaf_order for a native tree")
    if linkage is not None:
        if 5 not in pred_by_k:
            raise ValueError("Missing raw CTMap_leaf labels for the saved fit")
        leaves = _labels(pred_by_k[5], "CTMap_leaf", truth.index)
        pred_clades = _linkage_clades(linkage, leaf_order, leaves)
    else:
        leaves, pred_clades = _cut_clades(pred_by_k, "Predicted tree", truth.index)

    mapping = _leaf_mapping(truth, leaves)
    if mapping is None:
        return dict(rf_dist=np.nan, scaled_rf=np.nan, one_to_one=False, matched=0)
    mapped = {frozenset(mapping[leaf] for leaf in group) for group in pred_clades}
    rf = len(true_clades.symmetric_difference(mapped))
    # scikit-bio compare_rfd(rooted=True, proportion=True) divides the
    # symmetric difference by the total number of clades in the two trees.
    scaled = rf / (len(true_clades) + len(mapped))
    return dict(rf_dist=rf, scaled_rf=scaled, one_to_one=True, matched=int(rf == 0))
