"""Compare initial mixture sizes using the CTMap study's quality criteria."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .api import Result, fit_counts
from .neighborhood import integer, neighborhood_counts, suggest_neighbors


def compute_posterior_summary(
    gamma, cluster_order=None, assigned_labels=None, cell_ids=None, eps=1e-12
):
    """Return per-cell posterior probabilities, margin and entropy.

    Rows correspond to cells. The probabilities are used as supplied, including
    any mass lost to pruning. Unknown assigned labels receive a missing value.
    DataFrame columns and index supply the default cluster order and cell IDs.
    """
    if isinstance(gamma, pd.DataFrame):
        if cluster_order is None:
            cluster_order = gamma.columns
        if cell_ids is None:
            cell_ids = gamma.index
    gamma = np.asarray(gamma, dtype=float)
    if gamma.ndim != 2 or not all(gamma.shape):
        raise ValueError("gamma must be a nonempty 2D matrix")
    if not np.isfinite(gamma).all() or (gamma < 0).any() or (gamma > 1).any():
        raise ValueError("gamma must contain finite probabilities between 0 and 1")
    n, k = gamma.shape
    names = pd.Index([str(x) for x in (range(k) if cluster_order is None else cluster_order)])
    if len(names) != k or not names.is_unique:
        raise ValueError("Provide one distinct cluster label per gamma column")
    ids = [str(x) for x in (range(n) if cell_ids is None else cell_ids)]
    if len(ids) != n:
        raise ValueError("Provide one cell ID per gamma row")

    rows = np.arange(n)
    top = gamma.argmax(axis=1)
    first = gamma[rows, top]
    if k > 1:
        runner_up = gamma.copy()
        runner_up[rows, top] = -1
        second = runner_up.argmax(axis=1)
        second_prob = gamma[rows, second]
        del runner_up
    else:
        second = top
        second_prob = np.zeros(n)
    entropy = -np.sum(gamma * np.log(np.clip(gamma, eps, 1.0)), axis=1)
    out = pd.DataFrame(
        {
            "cell_id": ids,
            "posterior_top_label": names.take(top),
            "posterior_top_prob": first,
            "posterior_second_label": names.take(second),
            "posterior_second_prob": second_prob,
            "posterior_margin": first - second_prob,
            "posterior_entropy": entropy,
            "posterior_entropy_norm": entropy / np.log(max(k, 2)),
        }
    )
    if assigned_labels is not None:
        labels = np.asarray(assigned_labels).astype(str)
        if labels.shape != (n,):
            raise ValueError("Provide one assigned label per gamma row")
        idx = names.get_indexer(labels)
        out["assigned_label"] = labels
        out["assigned_posterior"] = np.where(idx >= 0, gamma[rows, idx], np.nan)
    return out


def _profile_jsd(p, q, eps=1e-12):
    """Base-two divergence with the study's numerical offset in both KL terms."""
    m = 0.5 * (p + q)

    def kl(a):
        return np.sum(a * np.log((a + eps) / (m + eps)))

    return 0.5 * (kl(p) + kl(q)) / np.log(2.0)


def compute_theta_redundancy(theta, cluster_order=None, jsd_threshold=0.03):
    """Summarize pairs of profiles with Jensen–Shannon divergence below a threshold.

    Without cluster_order the historical input orientation is types by components.
    With cluster_order, the matching axis indexes components. Rows take precedence
    for square matrices. For Result.profiles supply cluster_order=profiles.index.
    """
    profiles = np.asarray(theta, dtype=float)
    if profiles.ndim != 2 or not all(profiles.shape):
        raise ValueError("theta must be a nonempty 2D matrix")
    if not np.isfinite(profiles).all() or (profiles < 0).any():
        raise ValueError("theta must contain finite nonnegative values")
    if cluster_order is None or len(cluster_order) != profiles.shape[0]:
        profiles = profiles.T
    if cluster_order is not None and len(cluster_order) != profiles.shape[0]:
        raise ValueError("theta shape is incompatible with cluster_order length")
    if not 0 <= jsd_threshold <= 1:
        raise ValueError("jsd_threshold must be between 0 and 1")
    totals = profiles.sum(axis=1, keepdims=True)
    profiles = profiles / np.where(totals > 0, totals, 1)
    values = np.array([_profile_jsd(p, q) for p, q in combinations(profiles, 2)])
    redundant = int((values < jsd_threshold).sum())
    return {
        "theta_n_pairs": int(values.size),
        "theta_min_pairwise_jsd": float(values.min()) if values.size else np.nan,
        "theta_median_pairwise_jsd": float(np.median(values)) if values.size else np.nan,
        "theta_redundant_pair_count": redundant,
        "theta_redundant_pair_fraction": redundant / values.size if values.size else 0.0,
        "theta_jsd_threshold": float(jsd_threshold),
    }


def summarize_ctmap_fit_for_k(
    em_model,
    Y,
    labels=None,
    coords=None,
    cluster_order=None,
    requested_k=None,
    spatial_k=8,
    tiny_component_max_size=3,
    small_cluster_min_cells=50,
    theta_redundancy_jsd_threshold=0.03,
    cell_ids=None,
):
    """Summarize a Result or original EM object for a given initial component count.

    Supply counts Y, labels, cell IDs and coordinates in the fitted row order.
    Use the retained component IDs for labels. Labels from cut(k) may be renumbered.
    Pass requested_k explicitly if pruning reduced the number of components.
    """
    if isinstance(em_model, Result):
        gamma = em_model.memberships
        theta = em_model.profiles
        default_labels = em_model.leaf
        history = em_model.log_likelihood
        for table in (Y, labels, coords):
            if isinstance(table, (pd.Series, pd.DataFrame)) and not table.index.equals(
                gamma.index
            ):
                raise ValueError("Cell IDs and order must match the fitted rows")
    else:
        gamma = em_model.gamma
        theta = np.asarray(em_model.theta).T
        default_labels = em_model.class_membership if labels is None else labels
        history = getattr(em_model, "llk_history", None)
    Y = np.asarray(Y, dtype=float)
    n_cells, actual_k = np.shape(gamma)
    if Y.ndim != 2 or Y.shape != (n_cells, np.shape(theta)[1]):
        raise ValueError("Y must match the fitted cells and types")
    if cluster_order is None:
        cluster_order = gamma.columns if isinstance(gamma, pd.DataFrame) else range(actual_k)
    requested_k = actual_k if requested_k is None else integer(requested_k, "requested_k")
    labels = np.asarray(default_labels if labels is None else labels).astype(str)
    post = compute_posterior_summary(gamma, cluster_order, labels, cell_ids)
    counts = pd.Series(labels).value_counts()
    small_cluster_min_cells = integer(small_cluster_min_cells, "small_cluster_min_cells")
    effective = counts >= small_cluster_min_cells
    small_cells = int(counts[~effective].sum())
    total_count = float(Y.sum())
    if history is not None and len(history):
        loglik = float(history[-1])
    else:
        scores = Y @ np.log(np.asarray(em_model.theta) + 1e-12) + np.log(
            np.asarray(em_model.pi) + 1e-12
        )
        loglik = float(np.logaddexp.reduce(scores, axis=1).sum())
    summary = {
        "K": requested_k,
        "requested_k": requested_k,
        "actual_k": int(actual_k),
        "n_cells": int(n_cells),
        "total_count": total_count,
        "loglik": loglik,
        "loglik_per_count": loglik / total_count if total_count > 0 else np.nan,
        "small_cluster_min_cells": small_cluster_min_cells,
        "n_effective_clusters": int(effective.sum()),
        "effective_k_fraction": float(effective.sum() / requested_k),
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(counts.median()),
        "max_cluster_size": int(counts.max()),
        "small_cluster_cell_count": small_cells,
        "small_cluster_cell_fraction": small_cells / n_cells,
        "posterior_top_prob_median": float(post["posterior_top_prob"].median()),
        "posterior_margin_median": float(post["posterior_margin"].median()),
        "posterior_entropy_norm_mean": float(post["posterior_entropy_norm"].mean()),
        "assigned_posterior_median": float(post["assigned_posterior"].median()),
    }
    summary.update(
        compute_theta_redundancy(theta, cluster_order, theta_redundancy_jsd_threshold)
    )
    if coords is not None:
        from .metrics import compute_spatial_fragmentation

        summary.update(
            compute_spatial_fragmentation(
                labels,
                coords=coords,
                n_neighbors=spatial_k,
                tiny_component_max_size=tiny_component_max_size,
            )
        )
    return summary


def suggest_ctmap_k_from_summary(
    summary_df,
    min_effective_k_fraction=0.80,
    max_small_cluster_cell_fraction=0.10,
    min_posterior_margin_median=0.10,
    min_assigned_posterior_median=0.60,
    max_theta_redundant_pair_fraction=0.15,
    max_tiny_component_cell_fraction=0.05,
    min_fide=None,
    min_spatial_same_edge_fraction=None,
    min_delta_loglik_per_count=None,
):
    """Choose the largest K passing all checks, or the smallest K with fewest failures."""
    if summary_df.empty:
        raise ValueError("summary_df is empty")
    df = summary_df.sort_values("K").reset_index(drop=True)
    if df.K.isna().any() or not df.K.is_unique:
        raise ValueError("Provide one row per candidate K")
    thresholds = {
        "min_effective_k_fraction": min_effective_k_fraction,
        "max_small_cluster_cell_fraction": max_small_cluster_cell_fraction,
        "min_posterior_margin_median": min_posterior_margin_median,
        "min_assigned_posterior_median": min_assigned_posterior_median,
        "max_theta_redundant_pair_fraction": max_theta_redundant_pair_fraction,
        "max_tiny_component_cell_fraction": max_tiny_component_cell_fraction,
    }
    checks = {
        "effective_k_fraction": df.effective_k_fraction >= min_effective_k_fraction,
        "small_cluster_cell_fraction": df.small_cluster_cell_fraction
        <= max_small_cluster_cell_fraction,
        "posterior_margin_median": df.posterior_margin_median >= min_posterior_margin_median,
        "assigned_posterior_median": df.assigned_posterior_median
        >= min_assigned_posterior_median,
        "theta_redundant_pair_fraction": df.theta_redundant_pair_fraction
        <= max_theta_redundant_pair_fraction,
    }
    if "tiny_component_cell_fraction" in df:
        checks["tiny_component_cell_fraction"] = (
            df.tiny_component_cell_fraction <= max_tiny_component_cell_fraction
        )
    for col, key, threshold in (
        ("FIDE", "min_fide", min_fide),
        (
            "spatial_same_edge_fraction",
            "min_spatial_same_edge_fraction",
            min_spatial_same_edge_fraction,
        ),
        ("loglik_per_count", "min_delta_loglik_per_count", min_delta_loglik_per_count),
    ):
        if threshold is None:
            continue
        if col not in df:
            raise ValueError(f"{key} requires the {col} column")
        thresholds[key] = threshold
        if col == "loglik_per_count":
            passed = df[col].diff() >= threshold
            passed.iloc[0] = True
            checks["delta_loglik_per_count"] = passed
        else:
            checks[col] = df[col] >= threshold

    passed = pd.DataFrame(checks).fillna(False).astype(bool)
    failures = (~passed).sum(axis=1)
    eligible = [int(k) for k in df.loc[failures == 0, "K"]]
    if eligible:
        recommended = eligible[-1]
        reason = "largest K passing all quality filters"
    else:
        recommended = int(df.at[failures.idxmin(), "K"])
        reason = "no K passed all filters; selected smallest K among candidates with fewest failed filters"
    return {
        "recommended_k": recommended,
        "reason": reason,
        "eligible_ks": eligible,
        "failed_filters_by_k": {
            str(int(df.at[i, "K"])): row.index[~row].tolist() for i, row in passed.iterrows()
        },
        "thresholds": {key: float(value) for key, value in thresholds.items()},
    }


@dataclass
class KSelection:
    """Candidate diagnostics, decision and optional final fit."""

    summary: pd.DataFrame
    decision: dict
    result: Result | None
    n_neighbors: int
    selection: pd.DataFrame | None

    @property
    def recommended_k(self):
        return self.decision["recommended_k"]


def select_k(
    coordinates,
    cell_types,
    *,
    candidates,
    n_neighbors=None,
    include_self=False,
    neighborhood_options=None,
    refit=True,
    candidate_options=None,
    thresholds=None,
    spatial_k=8,
    tiny_component_max_size=3,
    small_cluster_min_cells=50,
    theta_redundancy_jsd_threshold=0.03,
    **fit_options,
):
    """Screen initial mixture sizes on one shared count table and spatial graph.

    The candidate pilot, main and M-step iteration limits default to at most 100
    each. Override these with candidate_options. Other fit_counts options are
    shared with the final refit. thresholds accepts the keyword criteria of
    suggest_ctmap_k_from_summary. Set refit=False to return diagnostics only.
    """
    from .metrics import build_spatial_knn_graph, compute_spatial_fragmentation

    sizes = sorted({integer(v, "candidate K") for v in candidates})
    if not sizes or sizes[-1] > len(coordinates):
        raise ValueError("Supply candidate sizes between one and the number of cells")
    if "n_components" in fit_options or (
        candidate_options and "n_components" in candidate_options
    ):
        raise ValueError("Use candidates to specify mixture sizes")
    selection = None
    if n_neighbors is None:
        n_neighbors, selection = suggest_neighbors(
            coordinates, cell_types, include_self=include_self, **(neighborhood_options or {})
        )
    elif neighborhood_options:
        raise ValueError("Choose a fixed n_neighbors or supply neighborhood_options")
    counts = neighborhood_counts(
        coordinates, cell_types, n_neighbors=n_neighbors, include_self=include_self
    )
    spatial_k = min(integer(spatial_k, "spatial_k"), len(counts) - 1)
    graph = build_spatial_knn_graph(coordinates, n_neighbors=spatial_k, symmetric=True)
    screen = dict(fit_options)
    for key in ("pilot_iter", "max_iter", "m_step_iter"):
        screen[key] = min(integer(screen.get(key, 100), key), 100)
    screen.update(candidate_options or {})

    rows = []
    for k in sizes:
        fitted = fit_counts(counts, cell_types, n_components=k, **screen)
        row = summarize_ctmap_fit_for_k(
            fitted,
            counts,
            requested_k=k,
            small_cluster_min_cells=small_cluster_min_cells,
            theta_redundancy_jsd_threshold=theta_redundancy_jsd_threshold,
        )
        row.update(
            compute_spatial_fragmentation(
                fitted.leaf,
                neighbors=graph,
                n_neighbors=spatial_k,
                tiny_component_max_size=tiny_component_max_size,
            )
        )
        row.update(f=int(n_neighbors), alpha=fitted.alpha)
        rows.append(row)
        del fitted
    summary = pd.DataFrame(rows)
    decision = suggest_ctmap_k_from_summary(summary, **(thresholds or {}))
    failed = decision["failed_filters_by_k"]
    summary["n_failed_filters"] = [len(failed[str(k)]) for k in sizes]
    summary["eligible"] = summary.n_failed_filters == 0
    result = None
    if refit:
        result = fit_counts(
            counts, cell_types, n_components=decision["recommended_k"], **fit_options
        )
        result.n_neighbors = int(n_neighbors)
        result.include_self = include_self
        result.selection = selection
    return KSelection(summary, decision, result, int(n_neighbors), selection)
