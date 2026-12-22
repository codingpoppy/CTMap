"""Check the study settings that reach the model without loading a tissue."""

import importlib
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest


def test_study_components(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "analysis"))
    study = importlib.import_module("study")
    monkeypatch.setattr(study, "load_section", lambda *args: (None, None))

    class StopBeforeFit(Exception):
        pass

    fit = Mock(side_effect=StopBeforeFit)
    monkeypatch.setattr(study.ctmap, "fit", fit)
    for name, extra, expected in [
        ("brain", [], 120),
        ("brain", ["--components", "80"], 80),
        ("brain", ["--regularization", "entropy"], 120),
        ("brain", ["--regularization", "entropy_floor", "--entropy-floor", "0.4"], 120),
        ("ileum", [], 25),
        ("simulation", [], 5),
    ]:
        args = ["study.py", name, "input.h5ad", str(tmp_path / "results"), *extra]
        monkeypatch.setattr(sys, "argv", args)
        with pytest.raises(StopBeforeFit):
            study.main()
        assert fit.call_args.kwargs["n_components"] == expected
        supplied = fit.call_args.kwargs
        if "--regularization" in extra:
            assert supplied["regularization"] == extra[1]
            assert "hill_floor" not in supplied
            if extra[1] == "entropy_floor":
                assert supplied["entropy_floor"] == 0.4
        else:
            assert supplied["regularization"] == "hill_floor"
            assert supplied["hill_floor"] == 1.5
