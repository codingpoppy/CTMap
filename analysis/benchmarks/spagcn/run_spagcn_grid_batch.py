"""Adaptive resolution search for a simulated section."""

from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import traceback

import numpy as np

import run_spagcn_grid as base
from spagcn_target_search import next_resolution


def _matching_record(path, dataset_id, p, resolution, seed):
    if path.is_file():
        try:
            with path.open() as handle:
                record = json.load(handle)
            if (
                record["dataset_id"] == dataset_id
                and record["p"] == p
                and base.number_component(record["resolution"])
                == base.number_component(resolution)
                and record["seed"] == seed
            ):
                return record
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return {}


def _completed_count(directory, dataset_id, p, resolution, seed):
    """Read both original-grid and adaptive checkpoints with saved predictions."""
    marker = directory / "metrics.json"
    record = _matching_record(marker, dataset_id, p, resolution, seed)
    if (
        record.get("status") == "completed"
        and type(record.get("actual_k")) is int
        and record["actual_k"] > 0
        and any((directory / name).is_file() for name in ("labels.csv.gz", "labels.csv"))
    ):
        return record["actual_k"]
    if marker.is_file():
        print("[spaGCN] Incomplete or mismatched checkpoint: {}".format(marker), flush=True)
    return None


def _previous_extra_counts(dataset, method, p, search):
    """Recover in-bounds trials and their successful counts for the configured seeds."""
    dataset_dir = base.dataset_output_directory(method["output_root"], dataset["id"])
    p_dir = dataset_dir / ("p_" + base.number_component(p))
    initial = {base.number_component(r) for r in method["resolution_values"]}
    previous = {}
    for directory in p_dir.glob("resolution_*"):
        token = directory.name[len("resolution_") :]
        if token in initial:
            continue
        try:
            resolution = float(token)
        except ValueError:
            continue
        if not search["min_resolution"] <= resolution <= search["max_resolution"]:
            continue
        counts = {}
        attempted = False
        for seed in method["parameters"]["seeds"]:
            leaf = directory / ("seed_" + str(seed))
            if not leaf.is_dir():
                continue
            k = _completed_count(leaf, dataset["id"], p, resolution, seed)
            if k is not None:
                counts[str(seed)] = k
                attempted = True
            else:
                # Failed and interrupted trials still use a resolution slot.
                # Only matching markers or a leaf interrupted before either commit count.
                markers = [leaf / "metrics.json", leaf / "failure.json"]
                if not any(path.is_file() for path in markers) or any(
                    _matching_record(path, dataset["id"], p, resolution, seed)
                    for path in markers
                ):
                    attempted = True
        if attempted:
            previous[resolution] = counts
    return previous


def _search_p(
    dataset,
    method,
    p,
    search,
    get_l,
    fit,
    resume,
    continue_on_error,
    failures,
    report,
    checkpoint,
):
    initial = method["resolution_values"]
    seeds = method["parameters"]["seeds"]
    trials = {}

    def save_progress():
        realized = {k for counts in trials.values() for k in counts.values()}
        report["realized_k"] = sorted(realized)
        report["missing_k"] = sorted(set(search["targets"]) - realized)
        report["tested_resolutions"] = list(trials)
        report["observed_counts"] = [
            {"resolution": r, "observed_k_by_seed": counts} for r, counts in trials.items()
        ]
        checkpoint()

    def evaluate(resolution):
        counts = trials.setdefault(resolution, {})
        for seed in seeds:
            if str(seed) in counts:
                continue
            directory = base.run_directory(
                method["output_root"], dataset["id"], resolution, p, seed
            )
            k = (
                _completed_count(directory, dataset["id"], p, resolution, seed)
                if resume
                else None
            )
            if k is None:
                # A shared length-scale error affects every fit for this p.
                length = get_l(p)
                try:
                    fit(resolution, p, seed, length)
                    k = _completed_count(directory, dataset["id"], p, resolution, seed)
                    if k is None:
                        raise RuntimeError(
                            "Missing spaGCN predictions for {}".format(directory)
                        )
                except Exception as exc:
                    failure = {
                        "dataset_id": dataset["id"],
                        "method": "spaGCN",
                        "resolution": resolution,
                        "p": p,
                        "seed": seed,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    base.write_json(directory / "failure.json", failure)
                    failures.append(failure)
                    traceback.print_exc()
                    if not continue_on_error:
                        save_progress()
                        raise
                    continue
            counts[str(seed)] = k
        save_progress()

    for resolution in initial:
        evaluate(resolution)

    # Each distinct extra resolution spends one place in the per-p budget. Always
    # count earlier successful outputs, even if a new request sets a lower budget.
    if resume:
        prior = _previous_extra_counts(dataset, method, p, search)
        report["prior_extra_resolutions"] = sorted(prior)
        for resolution in sorted(prior):
            trials[resolution] = prior[resolution]
        save_progress()
        for resolution in sorted(prior)[: search["max_extra"]]:
            if len(trials[resolution]) < len(seeds):
                evaluate(resolution)

    while report["missing_k"]:
        observed = {r: counts.values() for r, counts in trials.items() if counts}
        if not observed:
            report["stop_reason"] = "no_successful_fits"
            break
        if len(trials) - len(initial) >= search["max_extra"]:
            report["stop_reason"] = "max_extra"
            break
        candidate = next_resolution(observed, search, attempted=trials)
        if candidate is None:
            report["stop_reason"] = "no_candidate"
            break
        if candidate in trials:
            raise RuntimeError("Target search repeated resolution {}".format(candidate))
        print(
            "[spaGCN] p={} missing k={} -> trying resolution {}".format(
                p, report["missing_k"], candidate
            ),
            flush=True,
        )
        evaluate(candidate)
    else:
        report["stop_reason"] = "targets_met"
    save_progress()


def run_dataset(dataset, method, search, resume=True, continue_on_error=True):
    """Run one initial and adaptive sweep per p."""
    import scanpy as sc
    import SpaGCN as spg
    import torch

    dataset_id = dataset["id"]
    output = base.dataset_output_directory(method["output_root"], dataset_id)
    output.mkdir(parents=True, exist_ok=True)
    status = {
        "status": "running",
        "dataset_id": dataset_id,
        "settings": search,
        "target_search": [],
    }
    failures = []

    def checkpoint():
        base.write_json(output / "target_search_status.json", status)

    checkpoint()
    try:
        base.write_json(
            output / "resolved_config.json",
            {"dataset": dataset, "method": method, "target_search": search},
        )
        base.write_json(output / "versions.json", base.package_versions(spg, sc, torch))
        print("[spaGCN] reading {}".format(dataset["path"]), flush=True)
        adata = sc.read_h5ad(str(dataset["path"]))
        if dataset.get("expression_layer"):
            adata.X = adata.layers[dataset["expression_layer"]].copy()
        base.validate_anndata(adata, dataset)
        adata = base.apply_cell_filter(adata, dataset)
        truth_key = base.apply_ground_truth_transforms(adata, dataset)
        base.preprocess_expression(adata, method, spg, sc)

        coord = np.asarray(adata.obsm[dataset.get("spatial_key", "spatial")])[:, :2]
        adj_config = method.get("adjacency", {})
        if adj_config.get("histology", False):
            raise NotImplementedError(
                "The spaGCN simulation runner requires coordinate-only adjacency"
            )
        search_l = method.get("search_l", {})
        signature = base.search_l_signature(dataset, coord, adj_config, search_l)

        @lru_cache(maxsize=1)
        def adjacency():
            print(
                "[spaGCN] building adjacency once for {} cells".format(adata.n_obs),
                flush=True,
            )
            return spg.calculate_adj_matrix(
                x=coord[:, 0].tolist(),
                y=coord[:, 1].tolist(),
                alpha=float(adj_config.get("alpha", 1)),
                beta=float(adj_config.get("beta", 49)),
                histology=False,
            )

        @lru_cache(maxsize=None)
        def get_l(p):
            length = base.load_cached_l(output, p, signature)
            if length is None:
                print("[spaGCN] search_l for p={}".format(p), flush=True)
                length = spg.search_l(
                    p,
                    adjacency(),
                    start=float(search_l.get("start", 0.001)),
                    end=float(search_l.get("end", 1000)),
                    tol=float(search_l.get("tol", 0.01)),
                    max_run=int(search_l.get("max_run", 100)),
                )
                if length is None or not math.isfinite(length) or length <= 0:
                    raise RuntimeError(
                        "spaGCN search_l did not find a positive l for p={}".format(p)
                    )
                base.save_cached_l(output, dataset_id, p, length, signature)
            return length

        def fit(resolution, p, seed, length):
            base.run_one_grid_point(
                adata,
                adjacency(),
                length,
                dataset,
                method,
                resolution,
                p,
                seed,
                truth_key,
                spg,
                sc,
                torch,
            )

        for p in method["parameters"]["p_values"]:
            targets = sorted(search["targets"])
            report = {
                "p": p,
                "requested_k": targets,
                "tested_resolutions": [],
                "observed_counts": [],
                "realized_k": [],
                "missing_k": targets,
                "stop_reason": "running",
            }
            status["target_search"].append(report)
            _search_p(
                dataset,
                method,
                p,
                search,
                get_l,
                fit,
                resume,
                continue_on_error,
                failures,
                report,
                checkpoint,
            )
            print(
                "[spaGCN] p={} realized k={} missing k={} stop={}".format(
                    p, report["realized_k"], report["missing_k"], report["stop_reason"]
                ),
                flush=True,
            )

        base.collect_summary(output)
        base.build_consolidated_h5ad(adata, dataset, method, output)
        status["status"] = "failed" if failures else "completed"
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = "{}: {}".format(type(exc).__name__, exc)
        raise
    finally:
        failures_path = output / "failures.json"
        if failures:
            base.write_json(failures_path, failures)
        elif status["status"] == "completed" and failures_path.exists():
            failures_path.unlink()
        checkpoint()
    return failures
