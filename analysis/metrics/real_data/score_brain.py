"""Score completed brain partitions against one or more supplied annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
)

# Share the completed-run readers with the simulation evaluator.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from flat_method_readers import FlatRun, iter_flat_runs

METHODS = ("ctmap", "banksy", "cellcharter", "novae", "spagcn", "spatial_lda")


def check_ids(index, path):
    if index.has_duplicates or index.isna().any() or (index.str.strip() == "").any():
        raise ValueError(f"Expected unique, nonempty cell IDs in {path}")


def read_reference(path, columns):
    if path.suffix == ".h5ad":
        import anndata as ad

        section = ad.read_h5ad(path, backed="r")
        try:
            obs = section.obs
            keep = np.ones(len(obs), dtype=bool)
            if "parcellation_division" in obs:
                division = obs["parcellation_division"].astype("string")
                keep &= ~division.str.contains("unassigned", case=False, na=False).to_numpy(
                    dtype=bool
                )
            if "supertype" in obs:
                keep &= obs["supertype"].notna().to_numpy()
            if "spatial" in section.obsm:
                keep &= np.isfinite(np.asarray(section.obsm["spatial"])).all(axis=1)
            frame = obs.loc[keep, columns].copy()
            frame.index = frame.index.astype(str)
        finally:
            section.file.close()
    else:
        frame = pd.read_csv(
            path, dtype=str, keep_default_na=False, usecols=["cell_id", *columns]
        ).set_index("cell_id")[columns]
    check_ids(frame.index, path)
    frame = frame.astype("string")
    return frame.mask(frame.apply(lambda col: col.str.strip().eq("")))


def ctmap_runs(path):
    """Read study.py output, a separate post hoc partition, or long labels.csv."""
    if path.is_dir():
        path = next(
            (
                path / name
                for name in ("domains.csv", "dynamic_domains.csv", "labels.csv")
                if (path / name).is_file()
            ),
            path / "domains.csv",
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if {"cell_id", "label", "k"}.issubset(frame.columns):
        keys = [
            x
            for x in (
                "study_name",
                "dataset_name",
                "run_name",
                "label_col",
                "label_type",
                "k",
            )
            if x in frame
        ]
        for _, group in frame.groupby(keys, sort=False, dropna=False):
            info = group.iloc[0][keys].to_dict()
            yield FlatRun(
                "/".join(info.values()),
                path,
                group.set_index("cell_id")["label"],
                info,
                int(info["k"]),
            )
        return
    frame = frame.set_index("cell_id")
    for name in frame:
        match = re.fullmatch(r"(dynamic_)?k(\d+)(_clean)?", name)
        if match:
            yield FlatRun(name, path, frame[name], {"partition": name}, int(match[2]))


def novae_runs(directory):
    for folder in sorted(directory.glob("k_*")):
        if not (folder / "_SUCCESS.json").is_file():
            continue
        meta = json.loads((folder / "run_metadata.json").read_text())
        if meta.get("status") != "complete":
            continue
        path = folder / "labels.csv"
        frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("cell_id")
        yield FlatRun(
            folder.name,
            path,
            frame["cluster"],
            {"tree_level": meta.get("tree_level")},
            int(meta["requested_k"]),
        )


def score(run, reference):
    if run.error:
        raise ValueError(f"{run.source}: {run.error}")
    check_ids(run.labels.index, run.source)
    missing = reference.index.difference(run.labels.index)
    extra = run.labels.index.difference(reference.index)
    if len(missing) or len(extra):
        raise ValueError(
            f"{run.source}: {len(missing)} missing and {len(extra)} extra cell IDs"
        )
    labels = run.labels.reindex(reference.index).astype("string")
    for column, truth in reference.items():
        valid = truth.notna()
        observed = labels[valid]
        if len(observed) < 2 or observed.isna().any() or observed.str.strip().eq("").any():
            raise ValueError(
                f"{run.source}: insufficient annotated cells or incomplete predictions for {column}"
            )
        y, pred = truth[valid].to_numpy(dtype=str), observed.to_numpy(dtype=str)
        h, c, v = homogeneity_completeness_v_measure(y, pred)
        yield dict(
            ground_truth_col=column,
            run_id=run.run_id,
            requested_k=run.requested_k,
            realized_k=observed.nunique(),
            ground_truth_k=truth.nunique(),
            n_truth_cells=len(reference),
            n_evaluated_cells=len(pred),
            ami=adjusted_mutual_info_score(y, pred),
            ari=adjusted_rand_score(y, pred),
            homogeneity=h,
            completeness=c,
            v_measure=v,
            parameters_json=json.dumps(run.parameters, sort_keys=True),
            labels_path=str(run.source),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/brain.h5ad"))
    parser.add_argument("--columns", nargs="+", default=["parcellation_division"])
    parser.add_argument("--dataset-id", default="zhuang_abca_3")
    parser.add_argument("--benchmark-root", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--ctmap", type=Path, default=Path("results/brain120"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["ctmap"])
    parser.add_argument("--output", type=Path, default=Path("results/brain_metrics.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    if any(len(values) != len(set(values)) for values in (args.methods, args.columns)):
        parser.error("Methods and reference columns must be unique.")
    reference = read_reference(args.reference, args.columns)
    records = []
    for method in args.methods:
        directory = args.benchmark_root / method / args.dataset_id
        if method == "ctmap":
            directory = args.ctmap
            runs = ctmap_runs(directory)
        elif method == "novae":
            runs = novae_runs(directory)
        else:
            runs = iter_flat_runs(method, directory)
        previous = len(records)
        for run in runs:
            records.extend(
                dict(dataset_id=args.dataset_id, method=method, **row)
                for row in score(run, reference)
            )
        if len(records) == previous:
            parser.error(f"No completed {method} partitions under {directory}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame.from_records(records).to_csv(args.output, index=False, mode="x")
    print(f"Wrote {len(records)} partition and annotation pairs to {args.output}")


if __name__ == "__main__":
    main()
