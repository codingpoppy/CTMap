"""Dynamic cutting is independent of fitting and fixed-resolution cuts."""

import numpy as np
import pandas as pd
import pytest
import ctmap

dyn = pytest.importorskip("dynamicTreeCut")


def example():
    # Three tight pairs and a distinct singleton in a fourth type.
    x = np.array(
        [
            [12, 1, 0, 0],
            [11, 2, 0, 0],
            [0, 12, 1, 0],
            [0, 11, 2, 0],
            [1, 0, 12, 0],
            [2, 0, 11, 0],
            [0, 0, 0, 13],
        ]
    )
    z, d = ctmap.custom_js_linkage(x)
    return x, z, d


def test_real_dynamic_cut_is_separate_and_respects_leaf_order():
    x, z, d = example()
    ids = pd.Index([0, 2, 3, 5, 6, 7, 9], name="leaf")
    leaf = pd.Series(
        np.repeat(ids.to_numpy(), 13)[::-1], index=[f"c{i}" for i in range(91)], name="leaf"
    )
    model = ctmap.Result(
        leaf,
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(x, index=ids),
        z,
        0,
        np.array([]),
        distance_matrix=d,
    )
    before = model.cut(3)
    details = model.dynamic_cut(return_details=True)
    out = details["cell_labels"]
    assert details["n_domains"] == out.nunique()
    assert out.name == f"dynamic_k{out.nunique()}"
    assert out.index.equals(leaf.index)
    np.testing.assert_array_equal(out, leaf.map(details["leaf_table"]["dynamic_label"]))
    np.testing.assert_array_equal(
        details["final_labels"], ctmap.dynamic_tree_cut(z, d, x)["final_labels"]
    )
    pd.testing.assert_series_equal(before, model.cut(3))


def test_small_branch_handling(monkeypatch):
    x, z, d = example()

    def cores(*args, **options):
        assert not options["pamStage"]
        return {"labels": [1, 1, 2, 2, 0, 0, 0], "smallLabels": [0, 0, 0, 0, 3, 3, 0]}

    monkeypatch.setattr(dyn, "cutreeHybrid", cores)
    strict = ctmap.dynamic_tree_cut(z, d, x, alpha=0.01)
    assert list(strict["final_labels"]) == [1, 1, 2, 2, 3, 3, 4]
    assert len(strict["assignment_details"]) == 2
    assert strict["assignment_details"][0]["assignment_status"] == "rejected_new_group"
    local = ctmap.dynamic_tree_cut(z, d, x, alpha=None)
    assert set(local["final_labels"]) == {1, 2}
    assert local["jsd_threshold"] is None
    separate = ctmap.dynamic_tree_cut(z, d, x, respect_small_clusters=False, alpha=0.01)
    assert len(separate["assignment_details"]) == 3


@pytest.mark.parametrize("legacy", [False, True])
def test_saved_tree_no_fit_or_reconstruction(tmp_path, legacy, monkeypatch):
    x, z, d = example()
    names = [f"{i:03d}" for i in range(len(x))]
    cells = pd.DataFrame(
        {
            "cell_id": [f"{i:06d}" for i in range(x.sum())],
            "CTMap_leaf" if legacy else "leaf": np.repeat(names, x.sum(axis=1)),
        }
    )
    counts = pd.DataFrame(x, index=names)
    if legacy:
        cells.to_csv(tmp_path / "obs_labels.csv", index=False)
        counts.to_csv(tmp_path / "leaf_by_hierarchy_cell_type_counts.csv")
        np.savetxt(tmp_path / "tree_linkage_jsd.csv", z, delimiter=",")
        dist_path = tmp_path / "tree_distance_jsd.csv"
    else:
        cells.to_csv(tmp_path / "domains.csv", index=False)
        counts.to_csv(tmp_path / "leaf_counts.csv")
        pd.DataFrame(z, columns=["left", "right", "height", "leaves"]).to_csv(
            tmp_path / "tree.csv", index=False
        )
        dist_path = tmp_path / "leaf_distances.csv"

    def fail(*a, **kw):
        raise AssertionError("post hoc cutting cannot fit data or rebuild a dendrogram")

    monkeypatch.setattr(ctmap, "fit", fail)
    monkeypatch.setattr(ctmap, "custom_js_linkage", fail)
    first = ctmap.cut_saved_tree(tmp_path)
    assert list(first["cell_labels"].index) == cells.cell_id.to_list()
    np.savetxt(dist_path, d, delimiter=",")
    pd.testing.assert_series_equal(
        ctmap.cut_saved_tree(tmp_path)["cell_labels"], first["cell_labels"]
    )
    np.savetxt(dist_path, d[::-1, ::-1], delimiter=",")
    with pytest.raises(ValueError, match="distances"):
        ctmap.cut_saved_tree(tmp_path)


def test_no_detected_cores(monkeypatch):
    x, z, d = example()
    monkeypatch.setattr(dyn, "cutreeHybrid", lambda *args, **kwargs: np.zeros(len(x)))
    with pytest.raises(ValueError, match="no established"):
        ctmap.dynamic_tree_cut(z, d, x)
