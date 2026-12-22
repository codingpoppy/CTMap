import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "score", Path(__file__).parents[1] / "analysis" / "score.py"
)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def test_score_by_cell_id_and_realized_count():
    p = pd.DataFrame({"k5": ["x", "x", "y"], "second": ["x", "y", "y"]}, index=list("abc"))
    r = pd.DataFrame({"GT_k2": ["a", "b", "b"]}, index=list("cba"))
    scores = list(scorer.score(p, r, ["k5", "second"]))
    assert len(scores) == 2 and scores[0]["realized_k"] == 2
    assert scores[0]["AMI"] == pytest.approx(1)
    assert scores[1]["V_measure"] < 1
    assert list(scorer.score(p, r, ["k5"], "GT_k2")) == scores[:1]
    with pytest.raises(ValueError, match="Cell ID"):
        list(scorer.score(p.iloc[:2], r, ["k5"]))


def test_score_rejects_duplicated_ids(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("cell_id,k2\na,1\na,2\n")
    with pytest.raises(ValueError, match="repeated"):
        scorer.load(path)
