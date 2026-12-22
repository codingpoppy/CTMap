#!/usr/bin/env python3
"""Score completed simulation benchmark fits against truth at their realized k.

Supply --ctmap-fit and --reference-csv for one fit, or use batch reference files.
CTMap and Novae hierarchy recovery is evaluated once per fitted tree across all cuts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, homogeneity_completeness_v_measure,
)

from flat_method_readers import iter_flat_runs
from generate_sim_ground_truth import DATASET, PROJECT
from hierarchy_recovery_batch import hierarchy_score
from tree_method_readers import TreeRun, iter_tree_runs


DEFAULT_METHODS = ("ctmap", "novae", "banksy", "spagcn", "cellcharter", "spatial_lda")
METHODS = (*DEFAULT_METHODS, "banksy_ct", "cellcharter_ct")
LEVELS = (5, 4, 3, 2)
METRICS = ("ami", "ari", "homogeneity", "completeness", "v_measure")
FIT = ("dataset_id", "seed", "method", "run_id", "source", "parameters_json")
COUNTS = ("n_truth_cells", "n_evaluated_cells", "coverage")
SCHEMAS = {
    "run_metrics": (*FIT, "label_col", "requested_k", "realized_k", "ground_truth_k",
                    "ground_truth_col", *COUNTS, *METRICS),
    "hierarchy_metrics": (*FIT, "status", *COUNTS, "rf_dist", "scaled_rf",
                          "one_to_one", "matched", "detail"),
    "coverage": ("dataset_id", "seed", "method", "k", "n_scored_partitions"),
    "issues": ("dataset_id", "seed", "method", "run_id", "source", "label_col",
               "status", "detail"),
}


def method_name(value):
    key = value.lower().replace("-", "_")
    return "spatial_lda" if key in {"spalda", "spatiallda"} else key


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ks", required=True, nargs="+", metavar="K",
                        help="Realized cluster counts, e.g. --ks 2 4 or --ks 2,3,4,5")
    parser.add_argument("--methods", nargs="+", type=method_name, choices=METHODS,
                        help="Methods to score in batch mode (default: all six)")
    parser.add_argument("--ctmap-fit", type=Path, help="Score a single CTMap output directory")
    parser.add_argument("--reference-csv", type=Path, help="CSV with cell_id and GT_k2 through GT_k5")
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--dataset", default=DATASET, help="Simulation prefix preceding _seed_<integer>")
    parser.add_argument("--data-dir", type=Path, help="Simulation H5AD folder (optional if truth is present)")
    parser.add_argument("--truth-root", type=Path, help="Default: DATA_DIR/ground_truth")
    parser.add_argument("--benchmark-root", type=Path, help="Default: PROJECT/results/benchmark")
    parser.add_argument("--ctmap-root", type=Path, help="Parent of CTMap dataset directories; default: PROJECT/results/simulation")
    parser.add_argument("--method-dir", action="append", default=[], metavar="METHOD=TEMPLATE",
                        help="Override a method location, e.g. 'novae=results/alternate/novae/{dataset_id}'. "
                             "Without a placeholder, the dataset ID is appended. {seed} also works.")
    parser.add_argument("--output-dir", type=Path, help="Default: PROJECT/results/clustering_metrics_simulation/DATASET")
    parser.add_argument("--start-seed", "--seed-start", "--seed_start", type=int)
    parser.add_argument("--end-seed", "--seed-end", "--seed_end", type=int)
    parser.add_argument("--min-coverage", type=float, default=1.0,
                        help="Required fraction of truth cells with nonmissing labels (default 1.0)")
    parser.add_argument("--cell-set-policy", choices=("exact", "intersection"), default="exact")
    parser.add_argument("--force", action="store_true", help="Recompute even if the same labels and truth were scored before")
    args = parser.parse_args(argv)
    try:
        args.ks = sorted({int(k) for token in args.ks for k in token.split(",")})
    except ValueError:
        parser.error("--ks expects integers separated by commas or spaces")
    if not set(args.ks) <= set(LEVELS):
        parser.error("The simulation defines ground truth only at k=2,3,4,5")
    if args.start_seed is not None and args.end_seed is not None and args.start_seed > args.end_seed:
        parser.error("--start-seed must be <= --end-seed")
    if not 0 < args.min_coverage <= 1:
        parser.error("--min-coverage must be in (0, 1]")
    if bool(args.ctmap_fit) != bool(args.reference_csv):
        parser.error("--ctmap-fit and --reference-csv must be supplied together")
    if args.ctmap_fit:
        if args.methods and args.methods != ["ctmap"]:
            parser.error("--ctmap-fit evaluates CTMap alone")
        if args.method_dir or args.start_seed is not None or args.end_seed is not None:
            parser.error("Method paths and seed ranges apply only to batch scoring")
        args.methods = ["ctmap"]
        args.ctmap_fit = args.ctmap_fit.expanduser()
        args.reference_csv = args.reference_csv.expanduser()
        if not args.ctmap_fit.is_dir() or not args.reference_csv.is_file():
            parser.error("Provide an existing CTMap output directory and reference file")
        if args.output_dir is None:
            args.output_dir = args.ctmap_fit / "metrics"
    args.methods = list(dict.fromkeys(args.methods or DEFAULT_METHODS))
    args.method_dirs = {}
    for item in args.method_dir:
        method, sep, template = item.partition("=")
        method = method_name(method)
        if not sep or not template or method not in METHODS:
            parser.error(f"Invalid --method-dir {item!r}")
        try:
            template.format(dataset_id="example", seed=42)
        except (ValueError, KeyError, IndexError) as exc:
            parser.error(f"Invalid path template {template!r}: {exc}")
        args.method_dirs[method] = template
    results = args.project_dir.expanduser() / "results"
    args.data_dir = (args.data_dir or results / "simulation" / args.dataset).expanduser()
    args.truth_root = (args.truth_root or args.data_dir / "ground_truth").expanduser()
    args.ctmap_root = (args.ctmap_root or results / "simulation").expanduser()
    args.benchmark_root = (args.benchmark_root or results / "benchmark").expanduser()
    args.output_dir = (args.output_dir or results / "clustering_metrics_simulation" / args.dataset).expanduser()
    return args


def datasets(args):
    if args.reference_csv:
        name = args.reference_csv.name.removesuffix(".gz").removesuffix(".csv")
        match = re.search(r"(?:^|_)seed_(\d+)$", name)
        return [(int(match[1]) if match else "", name)]
    # The truth alone is sufficient on a host that only holds benchmark outputs.
    pattern = re.compile(re.escape(args.dataset) + r"_seed_(\d+)")
    names = set()
    if args.data_dir.is_dir():
        names.update(p.stem for p in args.data_dir.glob("*.h5ad") if p.is_file())
    if args.truth_root.is_dir():
        names.update(p.name for p in args.truth_root.iterdir() if p.is_dir())
    selected = []
    for name in names:
        match = pattern.fullmatch(name)
        if match:
            seed = int(match[1])
            if ((args.start_seed is None or seed >= args.start_seed)
                    and (args.end_seed is None or seed <= args.end_seed)):
                selected.append((seed, name))
    return sorted(selected)


def result_dir(args, method, dataset_id, seed):
    if args.ctmap_fit:
        return args.ctmap_fit
    template = args.method_dirs.get(method)
    if template:
        base = Path(template.format(dataset_id=dataset_id, seed=seed)).expanduser()
        return base if "{" in template else base / dataset_id
    base = args.ctmap_root if method == "ctmap" else args.benchmark_root / method
    return base / dataset_id


def read_truth(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("cell_id")
    if frame.empty or frame.index.has_duplicates or (frame.index == "").any():
        raise ValueError("Ground truth needs unique, nonempty cell IDs")
    truth = {}
    for k in LEVELS:
        labels = frame[f"GT_k{k}"]
        if labels.eq("").any() or labels.nunique() != k:
            raise ValueError(f"GT_k{k} must label all cells and contain exactly {k} groups")
        if k < 5 and (labels.groupby(truth[k+1]).nunique() != 1).any():
            raise ValueError(f"GT_k{k+1} is not nested in GT_k{k}")
        truth[k] = labels
    return truth


def align(labels, ids, policy):
    if labels.index.hasnans or labels.index.has_duplicates:
        raise ValueError("Missing or duplicate predicted cell IDs")
    if policy == "exact":
        missing = ids.difference(labels.index)
        extra = labels.index.difference(ids)
        if len(missing) or len(extra):
            raise ValueError(f"Cell-ID mismatch: {len(missing)} missing, {len(extra)} extra")
    return labels.reindex(ids).replace("", pd.NA)


def counts_for(valid, min_coverage):
    n = int(valid.sum())
    coverage = n / len(valid)
    if n < 2 or coverage < min_coverage:
        raise ValueError(f"Usable labels for {n}/{len(valid)} cells ({coverage:.2%}); "
                         f"--min-coverage is {min_coverage:.2%}")
    return dict(n_truth_cells=len(valid), n_evaluated_cells=n, coverage=coverage)


def agreement(truth, pred, cache):
    # The metric values depend only on the two aligned partitions. Canonical
    # codes also let repeated grid points reuse a score after a label permutation.
    a = np.asarray(pd.factorize(truth, sort=False)[0], dtype="<i8")
    b = np.asarray(pd.factorize(pred, sort=False)[0], dtype="<i8")
    digest = hashlib.sha256(a.tobytes())
    digest.update(b.tobytes())
    key = digest.hexdigest()
    if key not in cache:
        h, c, v = homogeneity_completeness_v_measure(a, b)
        cache[key] = [float(adjusted_mutual_info_score(a, b, average_method="arithmetic")),
                      float(adjusted_rand_score(a, b)), float(h), float(c), float(v)]
    return dict(zip(METRICS, cache[key]))


def score_flat(labels, truth, args, cache):
    pred = align(labels, truth[5].index, args.cell_set_policy)
    valid = pred.notna()
    counts = counts_for(valid, args.min_coverage)
    pred = pred.loc[valid]
    k = int(pred.nunique())
    if k not in args.ks:
        return None
    ref = truth[k].loc[valid]
    if ref.nunique() != k:
        raise ValueError(f"Only {ref.nunique()} of {k} ground-truth groups remain after alignment")
    return dict(realized_k=k, ground_truth_k=k, ground_truth_col=f"GT_k{k}",
                **counts, **agreement(ref, pred, cache))


def score_hierarchy(run, truth, args):
    if run.hierarchy_error:
        raise ValueError(run.hierarchy_error)
    ids = truth[5].index
    partitions = {k: align(labels, ids, args.cell_set_policy)
                  for k, labels in run.hierarchy_partitions.items()}
    if not partitions:
        raise ValueError("No hierarchy partitions available")
    valid = pd.DataFrame(partitions, index=ids).notna().all(axis=1)
    counts = counts_for(valid, args.min_coverage)
    ref = {k: v.loc[valid] for k, v in truth.items()}
    pred = {k: v.loc[valid] for k, v in partitions.items()}
    score = hierarchy_score(ref, pred, linkage=run.linkage, leaf_order=run.leaf_order)
    return dict(status="scored" if score["one_to_one"] else "unmatched_leaves",
                **counts, **score)


def load_cache(path, force):
    if force or not path.exists():
        return {}
    with path.open() as handle:
        return json.load(handle)


def save_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("w") as handle:
            json.dump(cache, handle, separators=(",", ":"))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Reports:
    def __init__(self, writers):
        self.writers = writers
        self.n_errors = 0
        self.n_scored = 0

    def row(self, table, **values):
        self.writers[table].writerow(values)
        if table == "run_metrics":
            self.n_scored += 1

    def issue(self, context, status, detail):
        self.row("issues", **{k: v for k, v in context.items() if k in SCHEMAS["issues"]},
                 status=status, detail=detail)
        self.n_errors += 1


def read_runs(method, directory):
    """Accept the tutorial and study CSVs alongside the original batch layouts."""
    source = directory / "domains.csv"
    if method != "ctmap" or not source.is_file():
        reader = iter_tree_runs if method in {"ctmap", "novae"} else iter_flat_runs
        yield from reader(method, directory)
        return

    run = TreeRun(directory.name, source)
    try:
        frame = pd.read_csv(source, dtype=str, keep_default_na=False).set_index("cell_id")
        if frame.index.has_duplicates or (frame.index == "").any():
            raise ValueError("Expected unique, nonempty cell identifiers")
        for name in frame.columns:
            match = re.fullmatch(r"k(\d+)(_clean)?", name)
            if match:
                run.partitions[name] = frame[name].replace("", pd.NA)
                run.requested_ks[name] = int(match[1])
        if not run.partitions:
            raise ValueError("No k-specific columns in domains.csv")
    except (OSError, KeyError, ValueError) as exc:
        run.error = str(exc)
        yield run
        return
    try:
        run.hierarchy_partitions = {5: frame["leaf"].replace("", pd.NA)}
        counts = pd.read_csv(directory / "leaf_counts.csv", dtype=str, keep_default_na=False)
        run.leaf_order = counts["leaf"].tolist()
        linkage = pd.read_csv(directory / "tree.csv", float_precision="round_trip")
        run.linkage = linkage[["left", "right", "height", "leaves"]].to_numpy(dtype=float)
    except (OSError, KeyError, ValueError) as exc:
        run.hierarchy_error = str(exc)
    yield run


def evaluate_method(reports, args, base, directory, truth, cache):
    counts = Counter()
    tree = base["method"] in {"ctmap", "novae"}
    discovered = 0
    for run in read_runs(base["method"], directory):
        discovered += 1
        fit = dict(**base, run_id=run.run_id, source=str(run.source),
                   parameters_json=json.dumps(run.parameters, sort_keys=True, default=str))
        for issue in getattr(run, "issues", []):
            reports.issue(fit, "partition_error", str(issue))
        if run.error:
            reports.issue(fit, "fit_error", run.error)
            if tree:
                reports.row("hierarchy_metrics", **fit, status="unavailable", detail=run.error)
            continue
        partitions = run.partitions if tree else {"label": run.labels}
        for name, labels in partitions.items():
            context = dict(**fit, label_col=name)
            try:
                scores = score_flat(labels, truth, args, cache)
            except (ValueError, TypeError, KeyError) as exc:
                reports.issue(context, "partition_error", str(exc))
                continue
            if scores is not None:
                nominal = run.requested_ks.get(name) if tree else run.requested_k
                reports.row("run_metrics", **context, requested_k=nominal, **scores)
                counts[scores["realized_k"]] += 1
        if tree:
            try:
                score = score_hierarchy(run, truth, args)
            except (ValueError, TypeError, KeyError) as exc:
                reports.row("hierarchy_metrics", **fit, status="unavailable", detail=str(exc))
                reports.issue(fit, "hierarchy_unavailable", str(exc))
            else:
                reports.row("hierarchy_metrics", **fit, **score)
    if not discovered:
        reports.issue(dict(**base, source=str(directory)), "no_completed_fits",
                      "No completed fit was found at this method location")
    return counts


def write_reports(reports, args, selected):
    cache_root = args.output_dir / ".score_cache" / f"v1-sklearn-{sklearn.__version__}"
    for seed, name in selected:
        base = dict(dataset_id=name, seed=seed)
        truth_path = args.reference_csv or args.truth_root / name / "ground_truth.csv.gz"
        cache_path = cache_root / (name + ".json")
        try:
            truth = read_truth(truth_path)
        except (OSError, ValueError, KeyError, EOFError) as exc:
            reports.issue(dict(**base, source=str(truth_path)), "ground_truth_error", str(exc))
            truth = None
        cache = load_cache(cache_path, args.force)
        before = reports.n_scored
        old_size = len(cache)
        for method in args.methods:
            context = dict(**base, method=method)
            counts = Counter()
            if truth is not None:
                directory = result_dir(args, method, name, seed)
                counts = evaluate_method(reports, args, context, directory, truth, cache)
            for k in args.ks:
                reports.row("coverage", **context, k=k, n_scored_partitions=counts[k])
        if len(cache) != old_size:
            save_cache(cache_path, cache)
        print(f"[{name}] {reports.n_scored - before} scored partitions", flush=True)


def main(argv=None):
    args = parse_args(argv)
    selected = datasets(args)
    if not selected:
        sys.exit(f"No {args.dataset}_seed_* datasets found in {args.data_dir} or {args.truth_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir, prefix=".evaluating-") as temp:
        temp = Path(temp)
        with ExitStack() as files:
            writers = {}
            for table, schema in SCHEMAS.items():
                handle = files.enter_context((temp / f"{table}.csv").open("w", newline="", encoding="utf-8"))
                writers[table] = csv.DictWriter(handle, fieldnames=schema)
                writers[table].writeheader()
            reports = Reports(writers)
            write_reports(reports, args, selected)
        for table in SCHEMAS:
            (temp / f"{table}.csv").replace(args.output_dir / f"{table}.csv")
    print(f"{reports.n_scored} scored partitions; {reports.n_errors} validation errors. "
          f"Reports: {args.output_dir}", flush=True)
    return int(reports.n_errors > 0 or reports.n_scored == 0)


if __name__ == "__main__":
    raise SystemExit(main())
