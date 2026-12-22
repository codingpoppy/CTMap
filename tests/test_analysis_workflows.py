"""Integration checks for the study entry points and shipped simulation."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "analysis" / "simulation"
EXAMPLE = ROOT / "data" / "simulation" / "sim_hierarchical_sc3_new_v2_2.0_seed_153.h5ad"


def test_mapping_and_example(monkeypatch):
    monkeypatch.syspath_prepend(str(SIM))
    import generate_h5ad as generator

    mapping = pd.read_csv(generator.MAPPING, keep_default_na=False)
    assert mapping.shape == (76, 2)
    assert mapping.cell_type.is_unique
    assert set(mapping.broad_class) == set(generator.CLASSES)
    expected = pd.read_csv(ROOT / "examples" / "seed_153.csv", float_precision="round_trip")
    from generate import generate

    pd.testing.assert_frame_equal(
        generate(153), expected, check_exact=False, rtol=0, atol=1e-14
    )


def test_expression_inputs(monkeypatch):
    ad = pytest.importorskip("anndata")
    monkeypatch.syspath_prepend(str(SIM))
    import generate_h5ad as generator
    import expression

    table = pd.read_csv(generator.MAPPING, keep_default_na=False)
    obs = table[["cell_type"]].copy()
    obs["layer"] = "test"
    obs.loc[len(obs)] = ["excluded type", "GALT"]
    obs.index = obs.index.astype(str)
    ref = ad.AnnData(X=np.ones((len(obs), 2)), obs=obs)
    example = ad.read_h5ad(EXAMPLE)

    def inspect_inputs(source, pools, names, codes, ids, **kw):
        assert source.shape == (76, 2)
        assert [len(x) for x in pools] == [4, 16, 2, 13, 11, 9, 21]
        assert kw["noise_scale"] == 2 and kw["librarysize"] == 10000
        assert kw["count_mode"] == "native" and kw["reference_mode"] == "pseudocounts"
        np.testing.assert_array_equal(ids, example.obs_names)
        np.testing.assert_array_equal(names[codes], example.obs.cell_type_biological)
        seeds = kw["seed_sequence"].spawn(len(names))
        expected = example.uns["simulation"]["scdesign3"]["seeds_per_type"]
        for i, group in enumerate(np.unique(codes)):
            draws = [int(s.generate_state(1)[0]) for s in seeds[group].spawn(4)]
            for j in (1, 2):
                draws[j] %= 2**31 - 1
            np.testing.assert_array_equal(draws, expected[i])
        return np.ones((len(codes), 2), dtype=int), {"noise_scale": kw["noise_scale"]}

    monkeypatch.setattr(expression, "sample_expression", inspect_inputs)
    generated = generator.simulate(153, ref)
    assert len(ref) == 77 and generated.shape == (5000, 2)
    np.testing.assert_array_equal(generated.obs.cell_type, example.obs.cell_type)
    np.testing.assert_array_equal(generated.obs.region_id, example.obs.region_id)
    np.testing.assert_allclose(
        generated.obsm["spatial"], example.obsm["spatial"], rtol=0, atol=1e-14
    )
    ref.obs.iloc[0, 0] = "unknown"
    with pytest.raises(ValueError, match="Unmapped"):
        generator.reference_pools(ref)


def test_brain_reader_alignment_and_missing_annotations(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "analysis" / "metrics" / "real_data"))
    import score_brain

    truth = tmp_path / "ref.csv"
    truth.write_text("cell_id,division,fine\n01,A,X\n02,A,Y\n03,B,\n04,B,Z\n")
    labels = tmp_path / "domains.csv"
    labels.write_text("cell_id,k2,k3\n04,2,3\n01,1,1\n03,2,3\n02,1,2\n")
    ref = score_brain.read_reference(truth, ["division", "fine"])
    part2, part3 = score_brain.ctmap_runs(labels)
    rows = [row for run in [part2, part3] for row in score_brain.score(run, ref)]
    assert len(rows) == 4
    assert rows[0]["ami"] == pytest.approx(1)
    assert rows[3]["v_measure"] == pytest.approx(1)
    assert [row["n_evaluated_cells"] for row in rows] == [4, 3, 4, 3]
    with pytest.raises(ValueError, match="missing"):
        list(score_brain.score(part2, ref.iloc[1:]))


def test_all_method_checkpoints(tmp_path):
    base = tmp_path / "results"
    ref = tmp_path / "truth.csv"
    ref.write_text("cell_id,division\n01,A\n02,A\n03,B\n04,B\n")
    labels = "04,2\n01,1\n03,2\n02,1\n"
    ctmap = tmp_path / "domains.csv"
    ctmap.write_text("cell_id,k2\n" + labels)
    methods = {
        "banksy": ("runs/fit", "metadata.json", "DONE"),
        "cellcharter": ("variants/test/n_layers_1/k_2/seed_0", "metrics.json", "SUCCESS"),
        "spagcn": ("p_0.5/resolution_0.2/seed_0", "metrics.json", None),
        "spatial_lda": (
            "n_topics_2/difference_penalty_1/seed_0",
            "metrics.json",
            "completed.json",
        ),
        "novae": ("k_2", "run_metadata.json", "_SUCCESS.json"),
    }
    for method, (folder, metadata, marker) in methods.items():
        d = base / method / "zhuang_abca_3" / folder
        d.mkdir(parents=True)
        status = {"cellcharter": "success", "novae": "complete"}.get(method, "completed")
        info = json.dumps({"status": status, "requested_k": 2, "actual_k": 2})
        (d / metadata).write_text(info)
        if marker:
            (d / marker).write_text(info)
        if method == "cellcharter":
            np.savez(
                d / "labels.npz", obs_names=["04", "01", "03", "02"], labels=[2, 1, 2, 1]
            )
        else:
            col = "cluster" if method == "novae" else "label"
            (d / "labels.csv").write_text(f"cell_id,{col}\n" + labels)
    out = tmp_path / "scores.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "analysis/metrics/real_data/score_brain.py"),
            "--reference",
            str(ref),
            "--columns",
            "division",
            "--benchmark-root",
            str(base),
            "--ctmap",
            str(ctmap),
            "--methods",
            "ctmap",
            *methods,
            "--output",
            str(out),
        ],
        check=True,
    )
    scores = pd.read_csv(out)
    assert set(scores.method) == {"ctmap", *methods}
    assert len(scores) == 6
    np.testing.assert_allclose(scores[["ami", "v_measure"]], 1.0)


def test_shared_brain_input(tmp_path, monkeypatch):
    ad = pytest.importorskip("anndata")
    monkeypatch.syspath_prepend(str(ROOT / "analysis"))
    monkeypatch.syspath_prepend(str(ROOT / "analysis" / "metrics" / "real_data"))
    from prepare_brain import prepare
    from score_brain import read_reference

    obs = pd.DataFrame(
        {
            "supertype": ["A", "A", "B", None, "C", "D"],
            "parcellation_category": ["cortex", "fiber tracts", "VS", "VS", "other", "other"],
            "parcellation_division": ["CTX", "F", "V", "V", "unassigned", "CTX"],
            "fine": ["L2", "F1", None, "V2", "residual", "L5"],
        },
        index=list("abcdef"),
    )
    xy = np.arange(12, dtype=float).reshape(6, 2)
    xy[-1] = np.nan
    data = ad.AnnData(X=np.ones((6, 2)), obs=obs, obsm={"spatial": xy})
    cleaned = prepare(data)
    assert list(cleaned.obs_names) == list("abc")
    assert list(cleaned.obs.parcellation_division) == ["CTX", "fiber tracts", "VS"]
    assert list(data.obs_names) == list("abcdef")
    path = tmp_path / "brain.h5ad"
    cleaned.write_h5ad(path)
    ref = read_reference(path, ["parcellation_division", "fine"])
    assert list(ref.index) == list("abc")
    assert ref.fine.isna().sum() == 1
