import numpy as np
import pandas as pd
import pytest
import ctmap


def test_self_count_is_exactly_one_including_with_ties():
    x = np.zeros((5, 2))
    for k in [1, 2, 5]:
        y = ctmap.neighborhood_counts(x, list("abcde"), n_neighbors=k, include_self=True)
        assert y.sum(axis=1).eq(k).all()
        assert np.all(y.to_numpy().diagonal() == 1)
    with pytest.raises(ValueError, match="exceed"):
        ctmap.neighborhood_counts(x, list("abcde"), n_neighbors=6, include_self=True)


def test_thresholds_and_legacy_fallback():
    x = np.arange(6)[:, None]
    df = pd.DataFrame({"types": list("aaabbb")})
    common = {"include_self": True, "max_pure_fraction": 1.0, "min_multi_fraction": 0.0}
    f, table = ctmap.suggest_neighbors(x, df.types, candidates=[2, 6], **common)
    assert f == 2 and table.P_multi.iloc[-1] == 1
    assert ctmap.suggest_neighbors(x, df.types, candidates=[2, 6], include_self=True)[0] == 6
    assert ctmap.suggest_f_values(df, "types", x, [1, 2])[0] is None
    with pytest.raises(ValueError, match="dominant_frac"):
        ctmap.suggest_neighbors(x, df.types, dominant_frac=2)
    model = ctmap.fit(
        x,
        df.types,
        n_components=2,
        include_self=True,
        neighborhood_options={"candidates": [2, 6]},
        alpha=0,
        max_iter=2,
        m_step_iter=5,
    )
    assert model.include_self and model.n_neighbors == 6


def test_hierarchy_checks_counts_and_crossing():
    df = pd.DataFrame({"T_k1": [1] * 4, "T_k2": [1, 1, 2, 2], "T_k3": [1, 1, 2, 3]})
    assert ctmap.validate_hierarchy_columns(df, "T", 3).ok.all()
    df["T_k3"] = [1, 2, 2, 3]
    report = ctmap.validate_hierarchy_columns(df, "T", 3, False)
    assert not report.ok.all() and report.observed_nunique.tolist() == [3, 2, 1]
    assert ctmap.validate_hierarchy_columns(df, "T", 3, check_nesting=False).ok.all()
    with pytest.raises(ValueError, match="T_k3"):
        ctmap.validate_hierarchy_columns(df, "T", 3)
    df["T_k3"] = [1, 2, 3, np.nan]
    assert not ctmap.validate_hierarchy_columns(df, "T", 3, False).ok.all()


def test_rooted_rf_requires_complete_matching():
    tree = np.array([[0, 1, 0.1, 2], [2, 3, 0.2, 2], [4, 5, 0.9, 4]])

    def rf(names):
        return ctmap.rooted_rf_distance(
            tree, tree, inferred_labels=list("abcd"), reference_labels=list(names)
        )

    assert rf("badc") == 0
    assert rf("acbd") == 4
    for bad in ("abcc", "acdf"):
        with pytest.raises(ValueError):
            rf(bad)


def test_adata_neighbor_storage_and_validation():
    pytest.importorskip("anndata")
    a = ctmap.make_ctmap_light_adata(
        pd.DataFrame({"type": list("abac")}, index=list("wxyz")), np.zeros((4, 2))
    )
    ctmap.cell_type_composition(a, "spatial", "type", k=2, include_self=True)
    idx = a.obsm["kNN_neighbor_index_2"]
    assert np.all(idx[:, 0] == np.arange(4)) and np.all(idx[:, 1] != idx[:, 0])
    counts = a.obsm["kNN_neighbor_type_frequency_2"]
    assert ctmap.validate_knn_frequency_table(counts, a, "type")
    assert counts.sum(axis=1).eq(2).all()
    with pytest.raises(ValueError, match="index"):
        ctmap.validate_knn_frequency_table(counts.iloc[::-1], a, "type")


def test_component_gain_and_self_edges():
    from scipy import sparse

    graph = sparse.diags([np.ones(4), np.ones(3)], [0, 1], shape=(4, 4)).tocsr()
    labels = ["a", "b", "b", "a"]
    score = ctmap.local_edge_agreement_gain(labels, [1, 2], "a", graph)
    assert score["n_incident_edges"] == 3 and score["delta_same_edges"] == 2
    assert score["delta_same_edge_fraction"] == pytest.approx(2 / 3)
    assert labels == ["a", "b", "b", "a"]
    assert ctmap.local_edge_agreement_gain(labels, [], "a", graph)["n_incident_edges"] == 0
