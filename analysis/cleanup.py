"""Study-specific postprocessing. Raw trees and assignments are never modified."""

from __future__ import annotations
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy.sparse.csgraph import connected_components
from ctmap.metrics import build_spatial_knn_graph, local_edge_agreement_gain


def compute_label_profiles(
    Y,
    labels,
    alpha: float = 0.5,
) -> Dict[str, np.ndarray]:
    """
    Compute label-specific composition profiles from local neighborhood count vectors.

    Parameters
    ----------
    Y:
        Array of shape (n_units, n_cell_types). Usually local cell-type counts or
        frequencies. Counts are preferred for likelihood-based cleanup.
    labels:
        Array-like labels of length n_units.
    alpha:
        Pseudocount added to each cell type.

    Returns
    -------
    theta_by_label:
        Dictionary mapping label -> normalized composition profile.
    """
    Y = np.asarray(Y, dtype=float)
    labels = np.asarray(labels).astype(str)

    if Y.ndim != 2:
        raise ValueError("Y must be a 2D array of local count/composition vectors.")
    if Y.shape[0] != labels.shape[0]:
        raise ValueError("Y and labels must have the same number of rows.")

    theta_by_label = {}

    for lab in pd.unique(labels):
        idx = labels == lab
        total = Y[idx].sum(axis=0).astype(float)
        theta = total + alpha
        theta = theta / theta.sum()
        theta_by_label[str(lab)] = theta

    return theta_by_label


def _safe_log_theta(theta, eps: float = 1e-12) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    theta = np.clip(theta, eps, None)
    theta = theta / theta.sum()
    return np.log(theta)


def _multinomial_profile_loglik(Y_component, theta) -> float:
    """
    Multinomial log likelihood up to constants:
        sum_m y_m log(theta_m)
    """
    y_sum = np.asarray(Y_component, dtype=float).sum(axis=0)
    return float(np.sum(y_sum * _safe_log_theta(theta)))


def _get_component_neighbor_labels(
    component_idx,
    labels,
    neighbors,
):
    """
    Get labels of neighbors outside a component.
    """
    labels = np.asarray(labels).astype(str)
    component_idx = np.asarray(component_idx, dtype=int)

    comp_mask = np.zeros(labels.shape[0], dtype=bool)
    comp_mask[component_idx] = True

    outside_neighbors = []

    for i in component_idx:
        start, end = neighbors.indptr[i], neighbors.indptr[i + 1]
        js = neighbors.indices[start:end]
        js = js[~comp_mask[js]]
        outside_neighbors.extend(js.tolist())

    if len(outside_neighbors) == 0:
        return np.array([], dtype=str), np.array([], dtype=int)

    outside_neighbors = np.asarray(outside_neighbors, dtype=int)
    return labels[outside_neighbors], outside_neighbors


def _posterior_candidate_stats(
    component_idx,
    current_label,
    target_label,
    proba,
    proba_label_order,
):
    """
    Compute posterior support statistics for a candidate relabeling.
    """
    if proba is None or proba_label_order is None:
        return {
            "current_posterior": np.nan,
            "target_posterior": np.nan,
            "posterior_loss": np.nan,
            "posterior_margin": np.nan,
        }

    label_to_col = {str(lab): j for j, lab in enumerate(proba_label_order)}

    current_label = str(current_label)
    target_label = str(target_label)

    if current_label not in label_to_col or target_label not in label_to_col:
        return {
            "current_posterior": np.nan,
            "target_posterior": np.nan,
            "posterior_loss": np.nan,
            "posterior_margin": np.nan,
        }

    cur = float(np.mean(proba[component_idx, label_to_col[current_label]]))
    tar = float(np.mean(proba[component_idx, label_to_col[target_label]]))

    return {
        "current_posterior": cur,
        "target_posterior": tar,
        "posterior_loss": cur - tar,
        "posterior_margin": cur - tar,
    }


def clean_isolated_components(
    labels,
    Y,
    theta_by_label,
    neighbors,
    proba=None,
    proba_label_order=None,
    s_max: int = 1,
    neighbor_frac_min: float = 0.80,
    margin_max: float = 0.05,
    target_posterior_loss_max: float = 0.05,
    ll_loss_per_count_max: float = 0.02,
    require_target_posterior_gate: bool = True,
    use_edge_continuity_gate: bool = True,
    min_edge_agreement_gain: int = 1,
    min_edge_agreement_gain_frac: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Conservatively clean isolated connected components in a label map.

    A candidate component is eligible for relabeling only if:
      1. Its connected-component size is <= s_max.
      2. A target label dominates its outside neighbors.
      3. The target label passes posterior gates, if posterior probabilities are supplied.
      4. The target label passes the multinomial likelihood gate.
      5. The relabeling improves local graph-edge continuity, if enabled.

    Parameters
    ----------
    labels:
        Current labels.
    Y:
        Local cell-type count/composition matrix of shape (n_cells, n_cell_types).
    theta_by_label:
        Dict mapping label -> composition profile.
    neighbors:
        Sparse adjacency matrix.
    proba:
        Optional posterior probabilities over labels.
    proba_label_order:
        Label order corresponding to proba columns.
    s_max:
        Maximum connected component size eligible for cleanup.
    neighbor_frac_min:
        Minimum fraction of outside neighbors supporting the candidate target.
    margin_max:
        Maximum allowed posterior margin current - target.
    target_posterior_loss_max:
        Maximum allowed posterior loss current - target.
    ll_loss_per_count_max:
        Maximum allowed multinomial log-likelihood loss per count.
    require_target_posterior_gate:
        If True, reject candidates when posterior information is missing or fails.
        If False, skip posterior gate when unavailable.
    use_edge_continuity_gate:
        If True, require local same-label edge gain.
    min_edge_agreement_gain:
        Minimum increase in same-label incident edges.
    min_edge_agreement_gain_frac:
        Minimum increase in same-label incident-edge fraction.

    Returns
    -------
    cleaned:
        Cleaned labels.
    report:
        Dictionary with accepted/rejected cleanup records.
    """
    labels = np.asarray(labels).astype(str)
    cleaned = labels.copy()
    Y = np.asarray(Y, dtype=float)

    if not sparse.issparse(neighbors):
        neighbors = sparse.csr_matrix(neighbors)
    neighbors = neighbors.tocsr()

    if Y.shape[0] != labels.shape[0]:
        raise ValueError("Y and labels must have the same number of rows.")
    if neighbors.shape[0] != labels.shape[0] or neighbors.shape[1] != labels.shape[0]:
        raise ValueError("neighbors shape must match number of labels.")

    accepted_records = []
    rejected_records = []

    unique_labels = pd.unique(labels)

    # Process each original label independently.
    for lab in unique_labels:
        lab = str(lab)
        idx_lab = np.where(cleaned == lab)[0]

        if len(idx_lab) == 0:
            continue

        # Subgraph for this label.
        subgraph = neighbors[idx_lab, :][:, idx_lab]

        n_components, comp_ids = connected_components(
            subgraph,
            directed=False,
            connection="weak",
        )

        if n_components <= 1:
            continue

        for comp_id in range(n_components):
            component_idx = idx_lab[comp_ids == comp_id]
            component_size = int(len(component_idx))

            if component_size > s_max:
                continue

            current_label = lab

            outside_neighbor_labels, outside_neighbor_idx = _get_component_neighbor_labels(
                component_idx=component_idx,
                labels=cleaned,
                neighbors=neighbors,
            )

            if len(outside_neighbor_labels) == 0:
                rejected_records.append(
                    {
                        "component_label": current_label,
                        "target_label": None,
                        "component_size": component_size,
                        "reject_reason": "no_outside_neighbors",
                    }
                )
                continue

            # Candidate target = most common outside-neighbor label.
            vals, counts = np.unique(outside_neighbor_labels, return_counts=True)

            # Exclude current label as target if present. For an isolated component,
            # outside current-label neighbors should be rare or absent, but this makes it explicit.
            valid = vals != current_label
            vals_valid = vals[valid]
            counts_valid = counts[valid]

            if len(vals_valid) == 0:
                rejected_records.append(
                    {
                        "component_label": current_label,
                        "target_label": None,
                        "component_size": component_size,
                        "reject_reason": "no_noncurrent_neighbor_target",
                    }
                )
                continue

            best_idx = int(np.argmax(counts_valid))
            target_label = str(vals_valid[best_idx])
            target_count = int(counts_valid[best_idx])
            neighbor_frac = float(target_count / counts.sum())

            base_record = {
                "component_label": current_label,
                "target_label": target_label,
                "component_size": component_size,
                "n_outside_neighbor_edges": int(counts.sum()),
                "target_neighbor_edges": target_count,
                "neighbor_frac": neighbor_frac,
            }

            if neighbor_frac < neighbor_frac_min:
                rejected_records.append(
                    {
                        **base_record,
                        "reject_reason": "insufficient_neighbor_support",
                    }
                )
                continue

            if current_label not in theta_by_label:
                rejected_records.append(
                    {
                        **base_record,
                        "reject_reason": "missing_current_theta",
                    }
                )
                continue

            if target_label not in theta_by_label:
                rejected_records.append(
                    {
                        **base_record,
                        "reject_reason": "missing_target_theta",
                    }
                )
                continue

            # Posterior gates.
            post_stats = _posterior_candidate_stats(
                component_idx=component_idx,
                current_label=current_label,
                target_label=target_label,
                proba=proba,
                proba_label_order=proba_label_order,
            )

            posterior_available = not np.isnan(post_stats["posterior_loss"])

            if require_target_posterior_gate:
                if not posterior_available:
                    rejected_records.append(
                        {
                            **base_record,
                            **post_stats,
                            "reject_reason": "posterior_unavailable",
                        }
                    )
                    continue

                if post_stats["posterior_loss"] > target_posterior_loss_max:
                    rejected_records.append(
                        {
                            **base_record,
                            **post_stats,
                            "reject_reason": "posterior_loss_too_large",
                        }
                    )
                    continue

                if post_stats["posterior_margin"] > margin_max:
                    rejected_records.append(
                        {
                            **base_record,
                            **post_stats,
                            "reject_reason": "posterior_margin_too_large",
                        }
                    )
                    continue

            # Likelihood gate.
            Y_component = Y[component_idx]
            ll_current = _multinomial_profile_loglik(
                Y_component,
                theta_by_label[current_label],
            )
            ll_target = _multinomial_profile_loglik(
                Y_component,
                theta_by_label[target_label],
            )

            total_count = float(np.sum(Y_component))
            if total_count <= 0:
                total_count = float(component_size)

            ll_loss = ll_current - ll_target
            ll_loss_per_count = float(ll_loss / total_count)

            ll_stats = {
                "ll_current": float(ll_current),
                "ll_target": float(ll_target),
                "ll_loss": float(ll_loss),
                "ll_loss_per_count": ll_loss_per_count,
            }

            if ll_loss_per_count > ll_loss_per_count_max:
                rejected_records.append(
                    {
                        **base_record,
                        **post_stats,
                        **ll_stats,
                        "reject_reason": "likelihood_loss_too_large",
                    }
                )
                continue

            # Check local edge agreement.
            edge_gain = local_edge_agreement_gain(
                labels=cleaned,
                component_idx=component_idx,
                target_label=target_label,
                neighbors=neighbors,
            )

            if use_edge_continuity_gate:
                if edge_gain["delta_same_edges"] < min_edge_agreement_gain:
                    rejected_records.append(
                        {
                            **base_record,
                            **post_stats,
                            **ll_stats,
                            **edge_gain,
                            "reject_reason": "edge_continuity_gain_too_small",
                        }
                    )
                    continue

                if edge_gain["delta_same_edge_fraction"] < min_edge_agreement_gain_frac:
                    rejected_records.append(
                        {
                            **base_record,
                            **post_stats,
                            **ll_stats,
                            **edge_gain,
                            "reject_reason": "edge_continuity_gain_frac_too_small",
                        }
                    )
                    continue

            # Accept candidate.
            cleaned[component_idx] = target_label

            accepted_records.append(
                {
                    **base_record,
                    **post_stats,
                    **ll_stats,
                    **edge_gain,
                    "accepted": True,
                }
            )

    report = {
        "n_changed_cells": int(np.sum(labels != cleaned)),
        "changed_cell_fraction": float(np.mean(labels != cleaned)),
        "n_accepted_components": int(len(accepted_records)),
        "n_rejected_components": int(len(rejected_records)),
        "accepted": accepted_records,
        "rejected": rejected_records,
    }

    return cleaned, report


def compute_hierarchy_label_posterior(
    gamma,
    leaf_labels,
    level_labels,
    cluster_order=None,
) -> Tuple[np.ndarray, list]:
    """
    Aggregate leaf-level posterior probabilities to a higher hierarchy level.

    Parameters
    ----------
    gamma:
        Array of shape (n_cells, n_leaf_clusters), posterior probabilities over leaves.
    leaf_labels:
        Leaf label assigned to each cell.
        This is used to infer the mapping from leaf cluster columns to level labels
        if cluster_order is supplied.
    level_labels:
        Higher-level labels assigned to each cell at the target hierarchy cut.
    cluster_order:
        Order of leaf labels corresponding to gamma columns.

    Returns
    -------
    proba:
        Array of shape (n_cells, n_level_labels), posterior probabilities over level labels.
    proba_label_order:
        List of level label names corresponding to proba columns.
    """
    gamma = np.asarray(gamma, dtype=float)
    leaf_labels = np.asarray(leaf_labels).astype(str)
    level_labels = np.asarray(level_labels).astype(str)

    if gamma.ndim != 2:
        raise ValueError("gamma must be a 2D posterior matrix.")
    if gamma.shape[0] != leaf_labels.shape[0] or gamma.shape[0] != level_labels.shape[0]:
        raise ValueError("gamma, leaf_labels, and level_labels must have matching rows.")

    if cluster_order is None:
        cluster_order = sorted(
            pd.unique(leaf_labels).tolist(),
            key=lambda x: int(x) if str(x).isdigit() else str(x),
        )

    cluster_order = [str(x) for x in cluster_order]

    if gamma.shape[1] != len(cluster_order):
        raise ValueError(
            "gamma.shape[1] does not match len(cluster_order). "
            "Provide the correct cluster_order corresponding to gamma columns."
        )

    # Infer leaf -> level mapping from observed labels.
    leaf_to_level = {}
    for leaf in cluster_order:
        idx = leaf_labels == leaf
        if idx.sum() == 0:
            continue
        vals, counts = np.unique(level_labels[idx], return_counts=True)
        leaf_to_level[leaf] = str(vals[np.argmax(counts)])

    proba_label_order = sorted(
        pd.unique(level_labels).tolist(),
        key=lambda x: int(x) if str(x).isdigit() else str(x),
    )
    proba_label_order = [str(x) for x in proba_label_order]
    level_to_col = {lab: j for j, lab in enumerate(proba_label_order)}

    proba = np.zeros((gamma.shape[0], len(proba_label_order)), dtype=float)

    for leaf_col, leaf in enumerate(cluster_order):
        if leaf not in leaf_to_level:
            continue
        lvl = leaf_to_level[leaf]
        if lvl not in level_to_col:
            continue
        proba[:, level_to_col[lvl]] += gamma[:, leaf_col]

    row_sum = proba.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    proba = proba / row_sum

    return proba, proba_label_order


def clean_cut(result, counts, coordinates, k):
    """Return a separate study display column. Leave the fitted hierarchy intact."""
    if not counts.index.equals(result.leaf.index):
        raise ValueError("counts must have the fitted cell IDs in the same order")
    if isinstance(coordinates, pd.DataFrame) and not coordinates.index.equals(counts.index):
        raise ValueError("coordinates and count table must have the same index")
    labels = result.cut(k).astype(str).to_numpy()
    y = counts.to_numpy(dtype=float)
    graph = build_spatial_knn_graph(coordinates, n_neighbors=8, symmetric=True)
    posterior, order = compute_hierarchy_label_posterior(
        result.memberships.to_numpy(),
        result.leaf.to_numpy(),
        labels,
        cluster_order=list(result.memberships.columns),
    )
    cleaned, _ = clean_isolated_components(
        labels=labels,
        Y=y,
        theta_by_label=compute_label_profiles(y, labels),
        neighbors=graph,
        proba=posterior,
        proba_label_order=order,
        s_max=1,
        neighbor_frac_min=0.85,
        margin_max=0.05,
        target_posterior_loss_max=0.03,
        ll_loss_per_count_max=0.01,
        require_target_posterior_gate=True,
        use_edge_continuity_gate=True,
        min_edge_agreement_gain=1,
        min_edge_agreement_gain_frac=0.0,
    )
    return pd.Series(cleaned.astype(int), index=counts.index, name=f"k{k}_clean")
