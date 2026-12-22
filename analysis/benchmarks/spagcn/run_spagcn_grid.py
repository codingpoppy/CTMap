"""Fit spaGCN at each resolution and store labels by cell identifier."""

import copy
import datetime as dt
from decimal import Decimal
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from scipy import sparse


def load_yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required in the spaGCN environment: pip install pyyaml"
        ) from exc

    path = Path(path).expanduser().resolve()
    with path.open("r") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("Configuration must contain a YAML mapping: {}".format(path))
    return value, path


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def safe_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def number_component(value):
    return safe_component(format(float(value), ".12g"))


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(json_safe(value), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def expand_resolution_sweep(sweep):
    if not isinstance(sweep, dict):
        raise ValueError("method_config must define a resolution_sweep mapping")

    explicit_values = sweep.get("values")
    range_keys = [key for key in ("start", "stop", "step") if key in sweep]
    if explicit_values is not None and range_keys:
        raise ValueError(
            "resolution_sweep must use either 'values' or start/stop/step, not both"
        )

    if explicit_values is not None:
        if not isinstance(explicit_values, list) or not explicit_values:
            raise ValueError("resolution_sweep.values must be a non-empty list")
        values = [float(value) for value in explicit_values]
    else:
        missing = [key for key in ("start", "stop", "step") if key not in sweep]
        if missing:
            raise ValueError("resolution_sweep is missing: {}".format(", ".join(missing)))
        start = Decimal(str(sweep["start"]))
        stop = Decimal(str(sweep["stop"]))
        step = Decimal(str(sweep["step"]))
        if step <= 0:
            raise ValueError("resolution_sweep.step must be positive")
        if stop < start:
            raise ValueError("resolution_sweep.stop must be at least start")
        values = []
        current = start
        while current <= stop:
            values.append(float(current))
            current += step

    if any(value <= 0 for value in values):
        raise ValueError("All spaGCN resolution values must be positive")
    # Preserve configured order while removing duplicates such as 0.1 and .10.
    return list(dict.fromkeys(values))


def validate_method_config(config):
    if str(config.get("method", "spagcn")).lower() != "spagcn":
        raise ValueError("method_config must have method: spagcn")

    parameters = config.get("parameters", {})
    p_values = parameters.get("p_values")
    seeds = parameters.get("seeds", [100])
    if not isinstance(p_values, list) or not p_values:
        raise ValueError("method_config parameters.p_values must be a non-empty list")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("method_config parameters.seeds must be a non-empty list")
    config["parameters"] = deep_merge(
        parameters,
        {
            "p_values": list(dict.fromkeys(float(p) for p in p_values)),
            "seeds": list(dict.fromkeys(int(s) for s in seeds)),
        },
    )
    config["resolution_values"] = expand_resolution_sweep(config.get("resolution_sweep"))

    if "output_root" not in config:
        raise ValueError("method_config is missing output_root")
    config["output_root"] = Path(config["output_root"]).expanduser().resolve()

    return config


def dataset_output_directory(output_root, dataset_id):
    return Path(output_root) / "spagcn" / safe_component(dataset_id)


def run_directory(output_root, dataset_id, resolution, p, seed):
    return (
        dataset_output_directory(output_root, dataset_id)
        / "p_{}".format(number_component(p))
        / "resolution_{}".format(number_component(resolution))
        / "seed_{}".format(int(seed))
    )


def search_l_cache_path(dataset_output_dir, p):
    return (
        Path(dataset_output_dir) / "search_l_cache" / "p_{}.json".format(number_component(p))
    )


def search_l_signature(dataset, coordinates, adjacency_config, search_l_config):
    """Describe every input that can change the p-to-l search result."""
    import numpy as np

    coordinate_array = np.ascontiguousarray(coordinates, dtype=np.float64)
    return {
        "dataset_id": str(dataset["id"]),
        "spatial_key": str(dataset.get("spatial_key", "spatial")),
        "coordinate_shape": [int(value) for value in coordinate_array.shape],
        "coordinate_sha256": hashlib.sha256(coordinate_array.tobytes()).hexdigest(),
        "adjacency": {
            "alpha": float(adjacency_config.get("alpha", 1)),
            "beta": float(adjacency_config.get("beta", 49)),
            "histology": bool(adjacency_config.get("histology", False)),
        },
        "search_l": {
            "start": float(search_l_config.get("start", 0.001)),
            "end": float(search_l_config.get("end", 1000)),
            "tol": float(search_l_config.get("tol", 0.01)),
            "max_run": int(search_l_config.get("max_run", 100)),
        },
    }


def load_cached_l(dataset_output_dir, p, signature):
    cache_path = search_l_cache_path(dataset_output_dir, p)
    if not cache_path.is_file():
        return None
    try:
        with cache_path.open("r") as handle:
            record = json.load(handle)
    except (OSError, ValueError) as exc:
        print(
            "[spaGCN] ignoring unreadable search_l cache {}: {}".format(cache_path, exc),
            flush=True,
        )
        return None

    try:
        cached_p = float(record.get("p", float("nan")))
    except (TypeError, ValueError):
        cached_p = float("nan")
    if (
        record.get("schema_version") != 1
        or cached_p != float(p)
        or record.get("signature") != signature
    ):
        print(
            "[spaGCN] search_l cache does not match current data/config for p={}; "
            "recomputing".format(p),
            flush=True,
        )
        return None
    try:
        l_value = float(record["l"])
    except (KeyError, TypeError, ValueError):
        print(
            "[spaGCN] search_l cache is missing a valid l for p={}; recomputing".format(p),
            flush=True,
        )
        return None
    if not math.isfinite(l_value) or l_value <= 0:
        print(
            "[spaGCN] search_l cache has a non-positive or non-finite l for p={}; "
            "recomputing".format(p),
            flush=True,
        )
        return None
    return l_value


def cached_p_l_records(dataset_output_dir):
    records = []
    cache_dir = Path(dataset_output_dir) / "search_l_cache"
    for cache_path in sorted(cache_dir.glob("p_*.json")):
        try:
            with cache_path.open("r") as handle:
                record = json.load(handle)
            records.append(
                {
                    "dataset_id": str(record["dataset_id"]),
                    "p": float(record["p"]),
                    "l": float(record["l"]),
                }
            )
        except (OSError, KeyError, TypeError, ValueError):
            # load_cached_l reports invalid cache files when their p is requested.
            continue
    return records


def write_p_l_correspondence(dataset_output_dir, summary=None):
    """Write the public p-to-l table, including searches saved before training."""
    import pandas as pd

    columns = ["dataset_id", "p", "l"]
    by_key = {}
    if summary is not None and len(summary):
        for record in summary[columns].to_dict("records"):
            by_key[(str(record["dataset_id"]), float(record["p"]))] = record
    # The dedicated cache is newer and takes precedence over legacy run metadata.
    for record in cached_p_l_records(dataset_output_dir):
        by_key[(record["dataset_id"], record["p"])] = record

    if by_key:
        table = pd.DataFrame(list(by_key.values()), columns=columns)
        table = table.sort_values(["p", "l"], kind="mergesort")
    else:
        table = pd.DataFrame(columns=columns)
    output_path = Path(dataset_output_dir) / "p_l_correspondence.csv"
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(str(temporary), str(output_path))


def save_cached_l(dataset_output_dir, dataset_id, p, l_value, signature):
    """Atomically checkpoint a completed search_l result before model training."""
    cache_path = search_l_cache_path(dataset_output_dir, p)
    write_json(
        cache_path,
        {
            "schema_version": 1,
            "dataset_id": str(dataset_id),
            "p": float(p),
            "l": float(l_value),
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "signature": signature,
        },
    )
    write_p_l_correspondence(dataset_output_dir)
    print("[spaGCN] saved search_l cache: {}".format(cache_path), flush=True)


def planned_runs(dataset, method_config):
    for p in method_config["parameters"]["p_values"]:
        for resolution in method_config["resolution_values"]:
            for seed in method_config["parameters"]["seeds"]:
                yield {
                    "dataset_id": dataset["id"],
                    "resolution": float(resolution),
                    "p": float(p),
                    "seed": int(seed),
                    "run_dir": run_directory(
                        method_config["output_root"],
                        dataset["id"],
                        resolution,
                        p,
                        seed,
                    ),
                }


def validate_anndata(adata, dataset):
    import numpy as np

    spatial_key = dataset.get("spatial_key", "spatial")
    if spatial_key not in adata.obsm:
        raise KeyError(
            "Dataset {!r}: obsm key {!r} not found; available keys: {}".format(
                dataset["id"], spatial_key, list(adata.obsm.keys())
            )
        )
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[1] < 2 or coords.shape[0] != adata.n_obs:
        raise ValueError(
            "Dataset {!r}: obsm[{!r}] must be n_cells x >=2; got {}".format(
                dataset["id"], spatial_key, coords.shape
            )
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ValueError(
            "Dataset {!r}: spatial coordinates contain NaN/Inf".format(dataset["id"])
        )

    sample_key = dataset.get("sample_key")
    if sample_key:
        if sample_key not in adata.obs:
            raise KeyError(
                "Dataset {!r}: sample_key {!r} not found".format(dataset["id"], sample_key)
            )
        n_samples = adata.obs[sample_key].nunique(dropna=False)
        if n_samples > 1:
            raise ValueError(
                "Dataset {!r} contains {} samples under {!r}. spaGCN would connect "
                "sections in one adjacency matrix; configure each section as a separate "
                "dataset entry.".format(dataset["id"], n_samples, sample_key)
            )


def apply_cell_filter(adata, dataset):
    cell_filter = dataset.get("cell_filter")
    if not cell_filter:
        return adata
    key = cell_filter.get("key")
    if key not in adata.obs:
        raise KeyError("cell_filter key {!r} not found in adata.obs".format(key))

    import numpy as np

    keep = np.ones(adata.n_obs, dtype=bool)
    values = adata.obs[key]
    exact = cell_filter.get("exclude_values", [])
    if exact:
        keep &= ~values.isin(exact).to_numpy()
    case_sensitive = bool(cell_filter.get("case_sensitive", True))
    for text in cell_filter.get("exclude_contains", []):
        matched = (
            values.astype("object")
            .fillna("")
            .astype(str)
            .str.contains(str(text), case=case_sensitive, regex=False, na=False)
        )
        keep &= ~matched.to_numpy()
    print(
        "[spaGCN] cell filter kept {}/{} cells".format(int(keep.sum()), adata.n_obs),
        flush=True,
    )
    if not keep.any():
        raise ValueError("cell_filter removed every cell")
    return adata[keep].copy()


def apply_ground_truth_transforms(adata, dataset):
    ground_truth = dataset.get("ground_truth")
    if not ground_truth:
        return None
    key = ground_truth.get("key")
    if key not in adata.obs:
        raise KeyError("ground_truth key {!r} not found in adata.obs".format(key))

    adata.obs[key] = adata.obs[key].astype("object")
    collapse = ground_truth.get("collapse_from")
    if collapse:
        source_key = collapse.get("key")
        if source_key not in adata.obs:
            raise KeyError("collapse_from key {!r} not found in adata.obs".format(source_key))
        for source_value, target_value in collapse.get("mapping", {}).items():
            mask = adata.obs[source_key] == source_value
            adata.obs.loc[mask, key] = target_value
    adata.obs[key] = adata.obs[key].astype("category")
    return key


def preprocess_expression(adata, method_config, spg, sc):
    preprocessing = method_config.get("preprocessing", {})
    adata.var_names_make_unique()
    min_cells = int(preprocessing.get("min_cells", 3))
    if min_cells > 0:
        spg.prefilter_genes(adata, min_cells=min_cells)
    if preprocessing.get("filter_special_genes", True):
        spg.prefilter_specialgenes(adata)
    if preprocessing.get("normalize_per_cell", True):
        # Scanpy's older normalize_per_cell cannot normalize integer arrays in place
        if sparse.issparse(adata.X):
            adata.X = adata.X.astype(np.float32)
        else:
            adata.X = np.asarray(adata.X, dtype=np.float32)
        sc.pp.normalize_per_cell(adata)
    if preprocessing.get("log1p", True):
        sc.pp.log1p(adata)
    adata.uns["spagcn_preprocessing"] = json_safe(preprocessing)


def calculate_metrics(ground_truth, labels):
    import pandas as pd
    from sklearn.metrics import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        homogeneity_completeness_v_measure,
    )

    if ground_truth is None:
        return {}
    valid = pd.Series(ground_truth).notna().to_numpy()
    if not valid.any():
        return {}
    truth = pd.Series(ground_truth).to_numpy()[valid]
    prediction = pd.Series(labels).to_numpy()[valid]
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(
        truth, prediction
    )
    return {
        "ARI": float(adjusted_rand_score(truth, prediction)),
        "AMI": float(adjusted_mutual_info_score(truth, prediction)),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "n_evaluated": int(valid.sum()),
    }


def save_spatial_plot(adata, spatial_key, prediction_key, path, config, sc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if spatial_key != "spatial":
        adata.obsm["spatial"] = adata.obsm[spatial_key]
    figure = sc.pl.embedding(
        adata,
        basis="spatial",
        color=prediction_key,
        return_fig=True,
        show=False,
        size=float(config.get("point_size", 1.0)),
    )
    axis = figure.gca()
    axis.set_aspect("equal")
    figure.savefig(
        path,
        dpi=int(config.get("dpi", 300)),
        bbox_inches="tight",
    )
    plt.close(figure)


def completed_run_records(dataset_output_dir):
    records = []
    for metrics_path in sorted(
        Path(dataset_output_dir).glob("p_*/resolution_*/seed_*/metrics.json")
    ):
        with metrics_path.open("r") as handle:
            record = json.load(handle)
        record["metrics_path"] = str(metrics_path)
        records.append(record)
    records.sort(
        key=lambda record: (
            float(record["p"]),
            int(record["seed"]),
            float(record["resolution"]),
        )
    )
    return records


def prediction_column_name(p, resolution, seed):
    return "spagcn_p{}_resolution{}_seed{}".format(
        number_component(p), number_component(resolution), int(seed)
    )


def collect_summary(dataset_output_dir):
    import pandas as pd

    rows = completed_run_records(dataset_output_dir)
    for row in rows:
        row.pop("metrics_path", None)
    if rows:
        summary = pd.DataFrame(rows)
        sort_columns = [c for c in ["p", "seed", "resolution"] if c in summary]
        summary = summary.sort_values(sort_columns, kind="mergesort")
    else:
        summary = pd.DataFrame()
    dataset_output_dir = Path(dataset_output_dir)
    if len(summary) and "prediction_column" not in summary.columns:
        summary["prediction_column"] = [
            prediction_column_name(p, resolution, seed)
            for p, resolution, seed in zip(
                summary["p"], summary["resolution"], summary["seed"]
            )
        ]
    summary.to_csv(dataset_output_dir / "summary.csv", index=False)

    write_p_l_correspondence(dataset_output_dir, summary)

    resolution_k_columns = [
        "dataset_id",
        "p",
        "seed",
        "resolution",
        "actual_k",
        "prediction_column",
    ]
    if len(summary):
        resolution_k = summary[resolution_k_columns].copy()
        resolution_k = resolution_k.sort_values(["p", "seed", "resolution"], kind="mergesort")
    else:
        resolution_k = pd.DataFrame(columns=resolution_k_columns)
    resolution_k.to_csv(dataset_output_dir / "resolution_k_correspondence.csv", index=False)
    return summary


def build_consolidated_h5ad(base_adata, dataset, method_config, dataset_output_dir):
    import numpy as np
    import pandas as pd
    from anndata import AnnData
    from scipy import sparse

    records = completed_run_records(dataset_output_dir)
    if not records:
        print("[spaGCN] no completed runs; consolidated H5AD not written", flush=True)
        return None

    expected_ids = pd.Index(base_adata.obs_names.astype(str), name="cell_id")
    obs = base_adata.obs.copy()
    prediction_columns = []

    for record in records:
        metrics_path = Path(record.pop("metrics_path"))
        labels_path = metrics_path.parent / "labels.csv.gz"
        if not labels_path.is_file():
            # Backward-compatible fallback for an interrupted run produced by
            # the earlier uncompressed checkpoint format.
            labels_path = metrics_path.parent / "labels.csv"
        if not labels_path.is_file():
            raise FileNotFoundError(
                "Completed run is missing its labels checkpoint: {}".format(
                    metrics_path.parent
                )
            )

        labels = pd.read_csv(labels_path, dtype={"cell_id": str, "label": str})
        required_columns = {"cell_id", "label"}
        if not required_columns.issubset(labels.columns):
            raise ValueError(
                "{} must contain columns {}".format(labels_path, sorted(required_columns))
            )
        if labels["cell_id"].duplicated().any():
            raise ValueError("Duplicate cell_id values in {}".format(labels_path))
        label_series = labels.set_index("cell_id")["label"]
        missing = expected_ids.difference(label_series.index)
        extra = label_series.index.difference(expected_ids)
        if len(missing) or len(extra):
            raise ValueError(
                "Cell IDs in {} do not match the dataset: {} missing, {} extra".format(
                    labels_path, len(missing), len(extra)
                )
            )

        column = prediction_column_name(record["p"], record["resolution"], record["seed"])
        if column in obs.columns:
            raise ValueError(
                "Prediction column {!r} already exists in the input obs".format(column)
            )
        obs[column] = pd.Categorical(label_series.reindex(expected_ids).to_numpy())
        prediction_columns.append(column)

    result = AnnData(
        X=sparse.csr_matrix((base_adata.n_obs, 0), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index([], dtype=str)),
    )
    spatial_key = dataset.get("spatial_key", "spatial")
    result.obsm["spatial"] = np.asarray(base_adata.obsm[spatial_key])[:, :2].copy()
    result.uns["spagcn_dataset_id"] = str(dataset["id"])
    result.uns["spagcn_n_completed_runs"] = int(len(records))
    result.uns["spagcn_prediction_columns"] = np.asarray(prediction_columns, dtype=str)
    result.uns["spagcn_method_config_json"] = json.dumps(
        json_safe(method_config), sort_keys=True
    )

    output_path = Path(dataset_output_dir) / "spagcn_results.h5ad"
    temporary_path = Path(dataset_output_dir) / "spagcn_results.tmp.h5ad"
    result.write_h5ad(temporary_path)
    os.replace(str(temporary_path), str(output_path))
    print(
        "[spaGCN] wrote consolidated {} with {} prediction columns".format(
            output_path, len(prediction_columns)
        ),
        flush=True,
    )
    return output_path


def package_versions(spg, sc, torch):
    versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "SpaGCN": getattr(spg, "__version__", "unknown"),
        "scanpy": getattr(sc, "__version__", "unknown"),
        "torch": getattr(torch, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if torch.cuda.is_available():
        try:
            versions["cuda_device"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return versions


def run_one_grid_point(
    base_adata,
    adjacency,
    l_value,
    dataset,
    method_config,
    resolution,
    p,
    seed,
    ground_truth_key,
    spg,
    sc,
    torch,
):
    import numpy as np
    import pandas as pd
    import random

    run_dir = run_directory(method_config["output_root"], dataset["id"], resolution, p, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    completion_marker = run_dir / "metrics.json"
    if completion_marker.exists():
        # A requested rerun should not retain a stale success marker if the new
        # attempt is interrupted or fails.
        completion_marker.unlink()
    started = time.time()
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    prediction_key = method_config.get("prediction_key", "spagcn_pred")

    train = method_config.get("train", {})
    learning_rate = float(train.get("lr", 0.05))
    tolerance = float(train.get("tol", 5e-3))

    adata = base_adata.copy()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(
        "[spaGCN] fitting dataset={} p={} resolution={} seed={}".format(
            dataset["id"], p, resolution, seed
        ),
        flush=True,
    )

    classifier = spg.SpaGCN()
    classifier.set_l(l_value)
    classifier.train(
        adata,
        adjacency,
        init_spa=bool(train.get("init_spa", True)),
        init=str(train.get("init", "louvain")),
        res=resolution,
        tol=tolerance,
        lr=learning_rate,
        max_epochs=int(train.get("max_epochs", 200)),
    )
    labels, _ = classifier.predict()
    labels = np.asarray(labels).astype(str)
    adata.obs[prediction_key] = pd.Categorical(labels)
    actual_k = int(pd.Series(labels).nunique(dropna=True))

    outputs = method_config.get("outputs", {})

    run_metadata = {
        "dataset_id": dataset["id"],
        "method": "spaGCN",
        "actual_k": actual_k,
        "p": float(p),
        "l": float(l_value),
        "resolution": float(resolution),
        "seed": int(seed),
        "prediction_key": prediction_key,
        "prediction_column": prediction_column_name(p, resolution, seed),
        "started_at_utc": started_at,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime_seconds": float(time.time() - started),
        "status": "completed",
        "run_dir": str(run_dir),
    }
    truth = adata.obs[ground_truth_key] if ground_truth_key else None
    run_metadata.update(calculate_metrics(truth, labels))

    label_data = {
        "cell_id": adata.obs_names.astype(str),
        "label": labels,
    }
    pd.DataFrame(label_data).to_csv(
        run_dir / "labels.csv.gz", index=False, compression="gzip"
    )

    if outputs.get("save_plot", True):
        save_spatial_plot(
            adata,
            dataset.get("spatial_key", "spatial"),
            prediction_key,
            run_dir / "spatial.png",
            outputs.get("plot", {}),
            sc,
        )
    pd.DataFrame([run_metadata]).to_csv(run_dir / "metrics.csv", index=False)
    failure_marker = run_dir / "failure.json"
    if failure_marker.exists():
        failure_marker.unlink()
    # Write this last: metrics.json is the completion marker used by --resume.
    write_json(run_dir / "metrics.json", run_metadata)
    print(
        "[spaGCN] completed resolution={} actual_k={} in {:.2f} min".format(
            resolution, actual_k, run_metadata["runtime_seconds"] / 60.0
        ),
        flush=True,
    )


def run_dataset(dataset, method_config, resume, continue_on_error):
    import numpy as np
    import scanpy as sc
    import SpaGCN as spg
    import torch

    if not dataset["path"].is_file():
        raise FileNotFoundError("Input AnnData not found: {}".format(dataset["path"]))

    dataset_output_dir = dataset_output_directory(method_config["output_root"], dataset["id"])
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        dataset_output_dir / "resolved_config.json",
        {"dataset": dataset, "method": method_config},
    )
    write_json(dataset_output_dir / "versions.json", package_versions(spg, sc, torch))

    print("[spaGCN] reading {}".format(dataset["path"]), flush=True)
    base_adata = sc.read_h5ad(str(dataset["path"]))
    expression_layer = dataset.get("expression_layer")
    if expression_layer:
        if expression_layer not in base_adata.layers:
            raise KeyError(
                "Dataset {!r}: expression_layer {!r} not found; available layers: {}".format(
                    dataset["id"], expression_layer, list(base_adata.layers.keys())
                )
            )
        base_adata.X = base_adata.layers[expression_layer].copy()
    validate_anndata(base_adata, dataset)
    base_adata = apply_cell_filter(base_adata, dataset)
    ground_truth_key = apply_ground_truth_transforms(base_adata, dataset)
    preprocess_expression(base_adata, method_config, spg, sc)

    spatial_key = dataset.get("spatial_key", "spatial")
    coordinates = np.asarray(base_adata.obsm[spatial_key])[:, :2]
    adjacency_config = method_config.get("adjacency", {})
    alpha = float(adjacency_config.get("alpha", 1))
    beta = float(adjacency_config.get("beta", 49))
    histology = bool(adjacency_config.get("histology", False))
    if histology:
        raise NotImplementedError(
            "This consolidated runner currently supports coordinate-only spaGCN "
            "(adjacency.histology: false), matching the supplied benchmark worker."
        )
    print(
        "[spaGCN] building adjacency once for {} cells".format(base_adata.n_obs), flush=True
    )
    adjacency = spg.calculate_adj_matrix(
        x=coordinates[:, 0].tolist(),
        y=coordinates[:, 1].tolist(),
        alpha=alpha,
        beta=beta,
        histology=False,
    )
    print(
        "[spaGCN] adjacency shape={} dtype={}".format(adjacency.shape, adjacency.dtype),
        flush=True,
    )

    search_l = method_config.get("search_l", {})
    l_signature = search_l_signature(dataset, coordinates, adjacency_config, search_l)
    failures = []
    for p in method_config["parameters"]["p_values"]:
        pending = []
        for resolution in method_config["resolution_values"]:
            for seed in method_config["parameters"]["seeds"]:
                run_dir = run_directory(
                    method_config["output_root"], dataset["id"], resolution, p, seed
                )
                if resume and (run_dir / "metrics.json").is_file():
                    print(
                        "[spaGCN] resume: skipping p={} resolution={} seed={}".format(
                            p, resolution, seed
                        ),
                        flush=True,
                    )
                else:
                    pending.append((resolution, seed))
        if not pending:
            continue

        l_value = load_cached_l(dataset_output_dir, p, l_signature)
        if l_value is None:
            print("[spaGCN] search_l for p={}".format(p), flush=True)
            l_value = spg.search_l(
                p,
                adjacency,
                start=float(search_l.get("start", 0.001)),
                end=float(search_l.get("end", 1000)),
                tol=float(search_l.get("tol", 0.01)),
                max_run=int(search_l.get("max_run", 100)),
            )
            if l_value is None:
                raise RuntimeError("spaGCN search_l did not find l for p={}".format(p))
            print("[spaGCN] p={} -> l={}".format(p, l_value), flush=True)
            save_cached_l(
                dataset_output_dir,
                dataset["id"],
                p,
                l_value,
                l_signature,
            )
        else:
            print(
                "[spaGCN] search_l cache hit: p={} -> l={}".format(p, l_value),
                flush=True,
            )

        for resolution, seed in pending:
            try:
                run_one_grid_point(
                    base_adata,
                    adjacency,
                    l_value,
                    dataset,
                    method_config,
                    resolution,
                    p,
                    seed,
                    ground_truth_key,
                    spg,
                    sc,
                    torch,
                )
            except Exception as exc:
                failure = {
                    "dataset_id": dataset["id"],
                    "method": "spaGCN",
                    "resolution": float(resolution),
                    "p": float(p),
                    "seed": int(seed),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "failed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
                failure_dir = run_directory(
                    method_config["output_root"], dataset["id"], resolution, p, seed
                )
                write_json(failure_dir / "failure.json", failure)
                failures.append(failure)
                traceback.print_exc()
                if not continue_on_error:
                    raise
            finally:
                collect_summary(dataset_output_dir)

    if failures:
        write_json(dataset_output_dir / "failures.json", failures)
    else:
        failures_path = dataset_output_dir / "failures.json"
        if failures_path.exists():
            failures_path.unlink()
    collect_summary(dataset_output_dir)
    build_consolidated_h5ad(base_adata, dataset, method_config, dataset_output_dir)
    return failures
