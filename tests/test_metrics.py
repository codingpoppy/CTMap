"""Small known partitions for matching, spatial diagnostics and tree evaluation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from ctmap import metrics as m


@pytest.fixture
def example():
    return pd.DataFrame(
        dict(
            k3=[1, 1, 2, 2, 3, 3],
            k2=[1, 1, 1, 1, 2, 2],
            fine=list("aabbcc"),
            coarse=list("xxxxyy"),
        )
    )


def test_edge_scores_and_fragments():
    # Chain of four cells. The middle edge joins two different groups.
    graph = sparse.diags(np.ones(3), -1).tocsr()
    labels = [1, 1, 2, 2]
    before = graph.copy()
    edge = m.spatial_edge_continuity(labels, graph)
    assert edge["n_edges"] == 3 and edge["n_boundary_edges"] == 1
    assert edge["same_edge_fraction"] == pytest.approx(2 / 3)
    assert m.fide_score(labels, graph) == pytest.approx(2 / 3)
    assert m.fide_score(labels, graph, n_classes=4) == pytest.approx(1 / 3)
    assert m.mean_fide_score(labels, graph, groups=[0, 0, 1, 1]) == pytest.approx(1)
    frag = m.compute_spatial_fragmentation(
        [1, 2, 2, 1], neighbors=graph, tiny_component_max_size=1
    )
    assert frag["n_same_label_components"] == 3
    assert frag["tiny_component_cell_fraction"] == 0.5
    assert frag["singleton_component_cell_count"] == 2
    assert (before != graph).nnz == 0


def test_graph_ties_and_empty_edges():
    xy = np.zeros((5, 2))
    plain = m.build_spatial_knn_graph(xy, n_neighbors=2, symmetric=False)
    assert plain.diagonal().sum() == 0
    np.testing.assert_array_equal(plain.sum(axis=1).A1, np.full(5, 2))
    inclusive = m.build_spatial_knn_graph(
        xy, n_neighbors=2, symmetric=False, include_self=True
    )
    assert inclusive.diagonal().sum() == 5
    np.testing.assert_array_equal(inclusive.sum(axis=1).A1, np.full(5, 2))
    assert np.isnan(m.fide_score([1], np.ones((1, 1))))
    assert m.spatial_edge_continuity([1, None], np.ones((2, 2)))["n_edges"] == 0
    with pytest.raises(ValueError):
        m.fide_score([1, 2], np.zeros((3, 3)))
    with pytest.raises(ValueError):
        m.compute_spatial_fragmentation([1, 2], neighbors=np.zeros((3, 3)))


def test_overlap_matching_and_label_agreement(example):
    example["k3"] = pd.Categorical(example.k3, categories=[1, 2, 3, 4])
    matches, table = m.match_clusters_to_ground_truth(example, "k3", "coarse")
    assert table.shape == (3, 2)
    assert matches.matched_coarse.tolist() == ["x", "x", "y"]
    assert matches.gt_fraction.tolist() == [0.5, 0.5, 1]
    scores = m.compute_label_agreement_metrics(example, "k3", "fine")
    for key in ["AMI", "ARI", "NMI", "homogeneity", "completeness", "V_measure"]:
        assert scores[key] == pytest.approx(1)
    scores = m.compute_label_agreement_metrics(example, "k3", "coarse")
    assert scores["homogeneity"] == pytest.approx(1)
    assert scores["completeness"] < 1


def test_mapping_one_to_one_and_many_to_one(example):
    mapped, detail, key = m.map_labels_to_reference(example.coarse, example.k3)
    assert len(key) == 3 and detail.accepted.sum() == 2
    assert sum(label.startswith("unmatched_") for label in mapped) == 2
    mapped, detail, key = m.map_labels_to_reference(
        example.coarse, example.k3, one_to_one=False
    )
    np.testing.assert_array_equal(mapped, example.coarse)
    assert detail.accepted.all()
    _, detail, _ = m.map_labels_to_reference(
        example.coarse, example.k3, coords=np.arange(6)[:, None], max_centroid_distance=0.2
    )
    assert detail.accepted.sum() == 1
    with pytest.raises(ValueError, match="indices"):
        m.map_labels_to_reference(example.coarse, example.k3[::-1])


def test_import_preserves_ids_and_rejects_duplicates(tmp_path):
    obs = pd.DataFrame(index=["001", "01"])
    data = SimpleNamespace(obs=obs, obs_names=obs.index, n_obs=len(obs))
    csv = tmp_path / "labels.csv"
    csv.write_text("cell_id,label\n01,x\n001,y\n")
    m.add_labels_from_csv(data, csv, "label")
    assert obs.label.tolist() == ["y", "x"]
    with pytest.raises(ValueError, match="exists"):
        m.add_labels_from_csv(data, csv, "label")
    csv.write_text("cell_id,label\n01,x\n01,y\n")
    with pytest.raises(ValueError, match="duplicated"):
        m.add_labels_from_csv(data, csv, "label", overwrite=True)
    assert obs.label.tolist() == ["y", "x"]


@pytest.mark.parametrize(
    "evaluate", [m.compute_gt_hierarchy_consistency, m.compute_gt_hierarchy_consistency_dice]
)
def test_boundary_crossing(example, evaluate):
    good = evaluate(example, ["k3", "k2"], ["fine", "coarse"])
    assert good["lineage_summary"]["mean_cell_lineage_monotonicity"] == 1
    assert good["merge_summary"]["premature_boundary_crossing_rate"] == 0
    assert good["gt_parent_map_quality"]["mapping_purity"].eq(1).all()
    example["k2"] = [1, 1, 2, 2, 1, 1]
    bad = evaluate(example, ["k3", "k2"], ["fine", "coarse"])
    assert bad["merge_summary"]["premature_boundary_crossing_rate"] == 1
    assert bad["merge_summary"]["n_evaluable_merge_events"] == 1


def test_persistent_triplet_scores_and_validation(example):
    def evaluate():
        return m.compute_persistent_triplet_agreement(
            example, ["k3", "k2"], ["fine", "coarse"], k_values=[3, 2]
        )

    perfect = evaluate()
    assert perfect["score"] == 1
    assert perfect["per_triplet"][0]["total_cell_triplets"] == 8
    # The correct closest pair meets one stage too early.
    example["k3"] = example.k2
    wrong_stage = evaluate()
    assert wrong_stage["relative_score"] == 1 and wrong_stage["wrong_stage_fraction"] == 1
    example.loc[0, "coarse"] = "y"
    with pytest.raises(ValueError, match="not nested"):
        evaluate()
