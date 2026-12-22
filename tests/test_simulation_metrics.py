"""Simulation readers and rooted tree recovery on small labeled partitions."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def simulation_path(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "analysis" / "metrics" / "simulation"
    monkeypatch.syspath_prepend(str(scripts))


def cuts(size=1):
    return {
        k: pd.Series(list(labels)).repeat(size).reset_index(drop=True)
        for k, labels in {5: "ABCDE", 4: "AACDE", 3: "AAADE", 2: "AAAAE"}.items()
    }


@pytest.mark.parametrize("size, accepted", [(20, True), (21, False)])
def test_minimum_jaccard_overlap(size, accepted):
    from hierarchy_recovery_batch import hierarchy_score

    truth = cuts(size)
    predicted = cuts(size)
    # The predicted A leaf retains one cell, so its best overlap is 1 / size.
    predicted[5].iloc[1:size] = "B"
    score = hierarchy_score(truth, predicted)
    assert score["one_to_one"] == accepted
    assert score["matched"] == int(accepted)
    if accepted:
        assert score["rf_dist"] == 0
    else:
        assert math.isnan(score["rf_dist"]) and math.isnan(score["scaled_rf"])


def test_novae_cuts_from_one_fit(tmp_path):
    from hierarchy_recovery_batch import hierarchy_score
    from tree_method_readers import iter_tree_runs

    truth = cuts()
    for k, labels in truth.items():
        folder = tmp_path / f"k_{k}"
        folder.mkdir()
        metadata = {"status": "complete", "inference_signature": "example", "requested_k": k}
        for filename in ("run_metadata.json", "_SUCCESS.json"):
            (folder / filename).write_text(json.dumps(metadata))
        records = labels.map(lambda x: f"D{ord(x)}").rename("cluster")
        records.iloc[::-1].to_csv(folder / "labels.csv", index_label="cell_id")

    (run,) = iter_tree_runs("novae", tmp_path)
    assert run.run_id == "example" and not run.issues
    assert hierarchy_score(truth, run.hierarchy_partitions)["rf_dist"] == 0

    # Replacing the AB clade with AC contributes one unique clade per tree.
    changed = {**truth, 4: pd.Series(list("ABADE"))}
    score = hierarchy_score(changed, run.hierarchy_partitions)
    assert score["rf_dist"] == 2 and score["matched"] == 0


def test_banksy_reader_uses_completed_runs_and_preserves_ids(tmp_path):
    from flat_method_readers import iter_flat_runs

    for name in ("finished", "pending"):
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        (folder / "labels.csv").write_text("cell_id,label\n002,1\n001,2\n")
        (folder / "metadata.json").write_text('{"status":"completed","resolution":0.4}')
    (tmp_path / "runs" / "finished" / "DONE").touch()

    (run,) = iter_flat_runs("banksy", tmp_path)
    assert run.error is None and run.parameters["resolution"] == 0.4
    assert run.labels.to_dict() == {"002": "1", "001": "2"}


def test_study_csv_scoring(tmp_path):
    from compute_sim_benchmark_metrics import main

    reference = tmp_path / "seed_153.csv"
    fit = tmp_path / "fit"
    fit.mkdir()
    truth = cuts()
    pd.DataFrame({f"GT_k{k}": v for k, v in truth.items()}).to_csv(
        reference, index_label="cell_id"
    )
    # Relabel leaves and reverse cell order so the score requires ID alignment.
    domains = pd.DataFrame({f"k{k}": v for k, v in truth.items()})
    domains["leaf"] = list("PQRST")
    domains.iloc[::-1].to_csv(fit / "domains.csv", index_label="cell_id")
    pd.DataFrame({"leaf": list("PQRST"), "type_a": [1] * 5}).to_csv(
        fit / "leaf_counts.csv", index=False
    )
    pd.DataFrame(
        [[0, 1, 0.1, 2], [5, 2, 0.2, 3], [6, 3, 0.3, 4], [7, 4, 0.4, 5]],
        columns=["left", "right", "height", "leaves"],
    ).to_csv(fit / "tree.csv", index=False)
    args = ["--ctmap-fit", str(fit), "--reference-csv", str(reference), "--ks", "2,3,4,5"]
    assert main(args) == 0
    out = fit / "metrics"
    scores = pd.read_csv(out / "run_metrics.csv")
    assert sorted(scores.realized_k) == [2, 3, 4, 5]
    assert (scores.ami - 1).abs().max() < 1e-10
    trees = pd.read_csv(out / "hierarchy_metrics.csv")
    assert trees.rf_dist.tolist() == [0] and trees.matched.tolist() == [1]
    assert pd.read_csv(out / "issues.csv").empty

    # Missing linkages leave the partition scores available.
    (fit / "tree.csv").unlink()
    assert main(args) == 1
    assert len(pd.read_csv(out / "run_metrics.csv")) == 4
    trees = pd.read_csv(out / "hierarchy_metrics.csv")
    assert trees.status.tolist() == ["unavailable"]
    assert trees.matched.isna().all()
