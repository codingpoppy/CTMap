"""Selection rules, posterior summaries and the single-table fit workflow."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ctmap import selection


def test_confidence_keeps_unallocated_mass_and_assigned_ids():
    gamma = pd.DataFrame([[0.8, 0.15], [0.25, 0.75]], index=["a", "b"], columns=[4, 8])
    tab = selection.compute_posterior_summary(gamma, assigned_labels=[8, "unknown"])
    assert tab.cell_id.tolist() == ["a", "b"]
    assert tab.posterior_top_label.tolist() == ["4", "8"]
    assert tab.posterior_second_label.tolist() == ["8", "4"]
    np.testing.assert_allclose(tab.posterior_margin, [0.65, 0.5])
    np.testing.assert_allclose(tab.assigned_posterior, [0.15, np.nan])
    np.testing.assert_allclose(
        tab.posterior_entropy_norm,
        -(gamma * np.log(gamma)).sum(axis=1) / np.log(2),
    )
    one = selection.compute_posterior_summary([[1]])
    assert one.posterior_margin.iat[0] == 1
    assert one.posterior_entropy_norm.iat[0] == 0
    with pytest.raises(ValueError, match="distinct"):
        selection.compute_posterior_summary(gamma, ["X", "X"])


def test_redundancy_supports_both_orientations_and_singletons():
    theta = np.array([[10, 0], [1, 0], [0, 3]])
    a = selection.compute_theta_redundancy(theta.T)
    b = selection.compute_theta_redundancy(theta, ["x", "y", "z"])
    assert a == b
    assert a["theta_n_pairs"] == 3
    assert a["theta_min_pairwise_jsd"] == 0
    assert a["theta_median_pairwise_jsd"] == pytest.approx(1)
    assert a["theta_redundant_pair_fraction"] == pytest.approx(1 / 3)
    assert (
        selection.compute_theta_redundancy(theta.T, jsd_threshold=0)[
            "theta_redundant_pair_count"
        ]
        == 0
    )
    assert selection.compute_theta_redundancy(theta[:1].T)["theta_n_pairs"] == 0


def test_legacy_summary_after_pruning():
    model = SimpleNamespace(
        gamma=np.array([[0.8, 0.2], [0.9, 0.1], [0.1, 0.9]]),
        class_membership=np.array([0, 0, 1]),
        theta=np.array([[0.8, 0.1], [0.1, 0.3], [0.1, 0.6]]),
        llk_history=[-10.0, -6.0],
    )
    tab = selection.summarize_ctmap_fit_for_k(
        model,
        np.ones((3, 3)),
        requested_k=4,
        small_cluster_min_cells=2,
    )
    assert tab["actual_k"] == 2
    assert tab["K"] == 4
    assert tab["effective_k_fraction"] == 0.25
    assert tab["small_cluster_cell_fraction"] == pytest.approx(1 / 3)
    assert tab["assigned_posterior_median"] == 0.9
    assert tab["loglik_per_count"] == pytest.approx(-6 / 9)
    assert "FIDE" not in tab


def test_all_six_criteria_and_fallback_with_unsorted_input():
    df = pd.DataFrame(
        {
            "K": [8, 3, 6],
            "effective_k_fraction": [0.79, 0.8, 0.8],
            "small_cluster_cell_fraction": [0.11, 0.1, 0.1],
            "posterior_margin_median": [0.09, 0.1, 0.1],
            "assigned_posterior_median": [0.59, 0.6, 0.6],
            "theta_redundant_pair_fraction": [0.16, 0.15, 0.15],
            "tiny_component_cell_fraction": [0.06, 0.05, 0.05],
            "loglik_per_count": [-0.7, -1.0, -0.98],
        },
        index=[4, 2, 8],
    )
    decide = selection.suggest_ctmap_k_from_summary
    decision = decide(df)
    assert decision["recommended_k"] == 6
    assert decision["eligible_ks"] == [3, 6]
    assert len(decision["failed_filters_by_k"]["8"]) == 6
    fallback = decide(df, min_posterior_margin_median=0.2)
    assert not fallback["eligible_ks"] and fallback["recommended_k"] == 3
    assert decide(df, min_delta_loglik_per_count=0.03)["recommended_k"] == 3
    assert "delta_loglik_per_count" not in df


def test_screen_shares_counts_and_refits_the_recommendation(monkeypatch):
    count = Mock(wraps=selection.neighborhood_counts)
    fit = Mock(wraps=selection.fit_counts)
    monkeypatch.setattr(selection, "neighborhood_counts", count)
    monkeypatch.setattr(selection, "fit_counts", fit)
    xy = np.arange(20)[:, None]
    labels = list("A" * 10 + "B" * 10)
    screen = selection.select_k(
        xy,
        labels,
        candidates=[3, 1, 2, 1],
        include_self=True,
        neighborhood_options={"candidates": [4]},
        small_cluster_min_cells=2,
        max_iter=2,
        pilot_iter=1,
        m_step_iter=3,
        candidate_options={"max_iter": 1},
    )
    assert count.call_count == 1
    assert fit.call_count == 4
    assert all(c.args[0] is fit.call_args.args[0] for c in fit.call_args_list)
    assert [c.kwargs["max_iter"] for c in fit.call_args_list] == [1, 1, 1, 2]
    assert fit.call_args.kwargs["n_components"] == screen.recommended_k
    assert screen.summary.K.tolist() == [1, 2, 3]
    assert screen.summary.spatial_graph_k.eq(8).all()
    assert screen.summary.FIDE.between(0, 1).all()
    assert screen.result.n_neighbors == screen.n_neighbors == 4
    assert screen.result.include_self is True
    assert screen.result.selection is screen.selection
    json.dumps(screen.decision, allow_nan=False)


def test_screen_without_refit():
    screen = selection.select_k(
        np.arange(10)[:, None],
        list("AB" * 5),
        candidates=[1],
        refit=False,
        n_neighbors=4,
        regularization="none",
        max_iter=1,
        m_step_iter=1,
    )
    assert screen.result is None and screen.selection is None
    assert screen.summary.alpha.iat[0] == 0
    assert screen.decision["eligible_ks"] == []
    assert screen.recommended_k == 1
    with pytest.raises(ValueError, match="candidate sizes"):
        selection.select_k(np.arange(10)[:, None], list("AB" * 5), candidates=[])
