from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import ctmap
from ctmap.core import effective_counts
from ctmap.hierarchy import cut_tree


def test_self_exclusion_with_tied_coordinates():
    y = ctmap.neighborhood_counts(np.zeros((6, 2)), list("abcdef"), n_neighbors=2)
    assert not y.to_numpy().diagonal().any()
    assert y.sum(axis=1).eq(2).all()


def test_index_validation():
    coords = pd.DataFrame({"x": [0, 1, 2]}, index=["a", "b", "c"])
    with pytest.raises(ValueError, match="order"):
        ctmap.neighborhood_counts(
            coords, pd.Series([1, 2, 3], index=["b", "a", "c"]), n_neighbors=1
        )
    with pytest.raises(ValueError, match="smaller"):
        ctmap.neighborhood_counts(coords, list("XYZ"), n_neighbors=3)
    with pytest.raises(ValueError, match="nonmissing"):
        ctmap.neighborhood_counts(coords, ["A", None, "B"], n_neighbors=1)
    with pytest.raises(ValueError, match="counts"):
        ctmap.fit_counts([[0, 0], [1, 2]], ["a", "b"], n_components=2)


def test_fallback_selects_smallest_maximizer():
    f, diag = ctmap.suggest_neighbors(np.arange(8)[:, None], ["x"] * 8, candidates=[6, 2, 3])
    assert f == 2 and (diag.P_multi == 0).all()


def test_seed_153_neighborhood_rule():
    data = pd.read_csv(Path(__file__).resolve().parents[1] / "examples" / "seed_153.csv")
    f, diag = ctmap.suggest_neighbors(data[["x", "y"]], data.cell_type)
    assert f == 8
    assert diag.f.tolist() == [5, 8, 14, 23, 39, 65, 108, 180, 300, 500]
    assert diag.P_multi.iloc[1] == pytest.approx(0.8726)
    assert diag.P_pure.iloc[1] == pytest.approx(0.0094)


def test_effective_counts_after_pruning():
    y = np.array([[4.0, 0.0], [0.0, 2.0]])
    gamma = np.array([[0.75, 0.20], [0.0, 1.0]])
    np.testing.assert_allclose(effective_counts(y, gamma), [3.0, 2.8])


def test_cut_by_merge_order():
    tree = ctmap.custom_js_linkage(
        [[5, 0], [5, 0], [0, 10], [0, 10]], return_distance_matrix=False
    )
    np.testing.assert_array_equal(tree[:, 2], [0.0, 0.0, 1.0])
    leaves = np.array([0, 1, 2, 3, 3])
    for k, expected in enumerate(
        [[1, 1, 1, 1, 1], [2, 2, 1, 1, 1], [2, 2, 3, 1, 1], [2, 4, 3, 1, 1]], 1
    ):
        np.testing.assert_array_equal(cut_tree(tree, leaves, k), expected)
    with pytest.raises(ValueError):
        cut_tree(tree, leaves, 5)


def test_count_input_numeric_types_and_determinism():
    x = pd.DataFrame([[9, 1]] * 12 + [[1, 9]] * 12, columns=[10, 20])
    kw = dict(n_components=2, max_iter=3, pilot_iter=2, m_step_iter=10)
    a = ctmap.fit_counts(x, [10] * 12 + [20] * 12, **kw)
    b = ctmap.fit_counts(x, [10] * 12 + [20] * 12, **kw)
    assert a.leaf_counts.to_numpy().sum() == len(x)
    assert a.alpha == pytest.approx(1.2)
    np.testing.assert_array_equal(a.leaf, b.leaf)
    np.testing.assert_allclose(a.profiles.sum(axis=1), 1, atol=1e-6)
    assert a.cut(1).eq(1).all()


def test_hill_floor_increases_diversity_of_a_dominated_profile():
    counts = np.tile([99, 1], (10, 1))
    options = dict(n_components=1, max_iter=2, m_step_iter=100)
    raw = ctmap.fit_counts(counts, list("A" * 10), alpha=0, **options)
    penalized = ctmap.fit_counts(counts, list("A" * 10), alpha=2000, **options)
    assert penalized.profiles.iloc[0, 0] < raw.profiles.iloc[0, 0]
    assert penalized.cut(1).eq(1).all()
    assert penalized.linkage.shape == (0, 4)
