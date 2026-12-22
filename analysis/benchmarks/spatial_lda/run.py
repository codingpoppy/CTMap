#!/usr/bin/env python3
"""Fit the spatial-LDA grid from the annotations and coordinates exported by prepare.py."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import importlib
import inspect
import itertools
import json
import logging
import math
import os
import pickle
import platform
import random
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from prepare import dataset_arguments, plan, source_info


METHOD_NAME = "spatial_lda"
PIPELINE_VERSION = "1.1.0"
CACHE_SCHEMA_VERSION = 3
RUN_SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot JSON-serialize {type(value).__name__}")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"YAML file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        result = yaml.safe_load(handle)
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise TypeError(f"Top-level YAML value must be a mapping: {path}")
    return result


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=json_default)
        handle.write("\n")
        tmp = Path(handle.name)
    os.replace(tmp, path)


def safe_unlink(path: Path) -> None:
    """Path.unlink(missing_ok=True), compatible with Python 3.7."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def atomic_write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as handle:
        yaml.safe_dump(
            json.loads(json.dumps(payload, default=json_default)),
            handle,
            sort_keys=False,
        )
        tmp = Path(handle.name)
    os.replace(tmp, path)


def atomic_write_csv(
    path: Path,
    frame: pd.DataFrame,
    *,
    index: bool = False,
    compression: Optional[str] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".tmp.gz" if compression == "gzip" else ".tmp"
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        frame.to_csv(tmp, index=index, compression=compression)
        os.replace(tmp, path)
    finally:
        safe_unlink(tmp)


def atomic_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        safe_unlink(tmp)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".tmp.npz", delete=False
    ) as handle:
        tmp = Path(handle.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        safe_unlink(tmp)


def canonical_number(value: int | float) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Grid values must be finite; received {value!r}")
    if numeric.is_integer():
        return str(int(numeric))
    return format(numeric, ".12g")


def path_number(value: int | float) -> str:
    return canonical_number(value).replace("-", "m").replace(".", "p")


def expand_grid_values(
    spec: Any, *, integer: bool, name: str, allow_zero: bool = False
) -> list[int | float]:
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes, bytearray)):
        values = list(spec)
    elif isinstance(spec, Mapping):
        required = {"start", "stop", "step"}
        missing = required.difference(spec)
        if missing:
            raise ValueError(f"{name} range is missing keys: {sorted(missing)}")
        start = float(spec["start"])
        stop = float(spec["stop"])
        step = float(spec["step"])
        if (
            not all(map(math.isfinite, (start, stop, step)))
            or step <= 0
            or start + step <= start
        ):
            raise ValueError(f"{name}.step must be positive")
        inclusive = bool(spec.get("inclusive", True))
        epsilon = abs(step) * 1e-9
        upper = stop + epsilon if inclusive else stop - epsilon
        values = []
        current = start
        while current <= upper:
            values.append(current)
            current += step
    else:
        raise TypeError(f"{name} must be a list or a start/stop/step mapping")

    converted: list[int | float] = []
    for raw in values:
        if integer:
            value = int(raw)
            if float(raw) != value:
                raise ValueError(f"{name} requires integer values; received {raw!r}")
            minimum = 0 if allow_zero else 1
            if value < minimum:
                raise ValueError(f"{name} values must be >= {minimum}")
        else:
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} values must be positive and finite")
        if value not in converted:
            converted.append(value)
    if not converted:
        raise ValueError(f"{name} expanded to an empty grid")
    return converted


def validate_method_config(cfg: Mapping[str, Any]) -> None:
    if cfg.get("method", METHOD_NAME) != METHOD_NAME:
        raise ValueError(f"method must be {METHOD_NAME!r}")
    if "output_root" not in cfg:
        raise ValueError("method config is missing output_root")
    grid = cfg.get("grid")
    if not isinstance(grid, Mapping):
        raise ValueError("method config is missing a grid mapping")
    for key in ("n_topics", "difference_penalties", "seeds"):
        if key not in grid:
            raise ValueError(f"method grid is missing {key}")


def resolve_grid(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    grid = cfg["grid"]
    n_topics = expand_grid_values(grid["n_topics"], integer=True, name="n_topics")
    penalties = expand_grid_values(
        grid["difference_penalties"], integer=False, name="difference_penalties"
    )
    seeds = expand_grid_values(grid["seeds"], integer=True, name="seeds", allow_zero=True)
    result = []
    for topics, penalty, seed in itertools.product(n_topics, penalties, seeds):
        result.append(
            {
                "requested_k": int(topics),
                "difference_penalty": float(penalty),
                "seed": int(seed),
            }
        )
    return result


def dataset_input_files(cfg: Mapping[str, Any]) -> list[tuple[str, Path]]:
    return [(key, Path(cfg[key])) for key in ("input_obs_csv", "input_spatial_npy")]


def import_spatial_lda() -> Any:
    # Spatial-LDA 0.1.3 uses np.float, removed in NumPy 1.24. This alias restores
    # the historical scalar name without changing numeric behavior.
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    import spatial_lda
    import spatial_lda.featurization
    import spatial_lda.model

    return spatial_lda


def module_version(module_name: str) -> Optional[str]:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else None


def collect_versions() -> dict[str, Any]:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        # Spatial-LDA 0.1.3 does not expose __version__, so this may be null.
        # Version reporting is diagnostic only and never blocks a run.
        "spatial_lda": module_version("spatial_lda"),
        "numpy": module_version("numpy"),
        "pandas": module_version("pandas"),
        "scipy": module_version("scipy"),
        "scikit_learn": module_version("sklearn"),
        "anndata": module_version("anndata"),
    }


def apply_row_operations(obs: pd.DataFrame, dataset_cfg: Mapping[str, Any]) -> pd.DataFrame:
    result = obs.copy()
    operations = dataset_cfg.get("row_operations", {}) or {}
    if not isinstance(operations, Mapping):
        raise TypeError("row_operations must be a mapping")

    for rule in operations.get("exclude", []) or []:
        if not isinstance(rule, Mapping):
            raise TypeError("Each row_operations.exclude rule must be a mapping")
        column = str(rule["column"])
        if column not in result:
            raise KeyError(f"Exclusion column not found: {column}")
        series = result[column]
        if "contains" in rule:
            mask = series.astype(str).str.contains(
                str(rule["contains"]),
                case=bool(rule.get("case", False)),
                regex=False,
                na=False,
            )
        elif "regex" in rule:
            mask = series.astype(str).str.contains(
                str(rule["regex"]),
                case=bool(rule.get("case", False)),
                regex=True,
                na=False,
            )
        elif "values" in rule:
            mask = series.isin(list(rule["values"]))
        else:
            raise ValueError("Exclusion rule requires contains, regex, or values")
        result = result.loc[~mask].copy()

    for rule in operations.get("include", []) or []:
        if not isinstance(rule, Mapping):
            raise TypeError("Each row_operations.include rule must be a mapping")
        column = str(rule["column"])
        if column not in result:
            raise KeyError(f"Inclusion column not found: {column}")
        if "values" not in rule:
            raise ValueError("Inclusion rule requires values")
        result = result.loc[result[column].isin(list(rule["values"]))].copy()

    for rule in operations.get("recode", []) or []:
        if not isinstance(rule, Mapping):
            raise TypeError("Each row_operations.recode rule must be a mapping")
        target = str(rule["target_column"])
        when = str(rule.get("when_column", target))
        if target not in result or when not in result:
            raise KeyError(f"Recode columns not found: target={target}, when={when}")
        if "equals" in rule:
            mask = result[when] == rule["equals"]
        elif "values" in rule:
            mask = result[when].isin(list(rule["values"]))
        elif "regex" in rule:
            mask = (
                result[when]
                .astype(str)
                .str.contains(str(rule["regex"]), regex=True, na=False)
            )
        else:
            raise ValueError("Recode rule requires equals, values, or regex")
        if pd.api.types.is_categorical_dtype(result[target]):
            result[target] = result[target].astype(object)
        result.loc[mask, target] = rule["value"]

    if not result.index.is_unique:
        raise ValueError("Cell IDs must be unique after row operations")
    if result.empty:
        raise ValueError("Dataset has zero cells after row operations")
    return result


def load_processed_dataset(
    dataset_id: str, dataset_cfg: Mapping[str, Any]
) -> tuple[pd.DataFrame, np.ndarray]:
    cell_type_col = str(dataset_cfg["cell_type_col"])
    reference_col = dataset_cfg.get("reference_col")
    obs_path = Path(str(dataset_cfg["input_obs_csv"])).expanduser().resolve()
    spatial_path = Path(str(dataset_cfg["input_spatial_npy"])).expanduser().resolve()
    cell_id_col = str(dataset_cfg.get("cell_id_col", "cell_id"))
    obs = pd.read_csv(
        obs_path, converters={cell_id_col: str}, compression="infer", low_memory=False
    )
    if cell_id_col not in obs:
        raise KeyError(f"{dataset_id}: sidecar cell ID column {cell_id_col!r} not found")
    cell_ids = obs.pop(cell_id_col)
    if cell_ids.isna().any() or (cell_ids == "").any():
        raise ValueError(f"{dataset_id}: sidecar cell IDs contain missing values")
    obs.index = cell_ids.astype(str)
    if not obs.index.is_unique:
        raise ValueError(f"{dataset_id}: sidecar cell IDs must be unique")
    coords_all = np.load(spatial_path, allow_pickle=False)
    if len(obs) != len(coords_all):
        raise ValueError(
            f"{dataset_id}: sidecar row mismatch: obs={len(obs)}, spatial={len(coords_all)}"
        )
    original_index = obs.index.copy()
    if cell_type_col not in obs:
        raise KeyError(f"{dataset_id}: cell type column {cell_type_col!r} not found")
    if reference_col is not None and reference_col not in obs:
        raise KeyError(f"{dataset_id}: reference column {reference_col!r} not found")
    obs = apply_row_operations(obs, dataset_cfg)
    positions = (
        pd.Series(np.arange(len(original_index)), index=pd.Index(original_index))
        .loc[obs.index]
        .to_numpy()
    )
    coords = np.asarray(coords_all)[positions]
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"{dataset_id}: spatial coordinates must have at least two columns")
    coords = np.asarray(coords[:, :2], dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError(f"{dataset_id}: spatial coordinates contain non-finite values")
    if obs[cell_type_col].isna().any():
        raise ValueError(f"{dataset_id}: {cell_type_col!r} contains missing values")
    return obs, coords


def candidate_f_values(pre_cfg: Mapping[str, Any], n_cells: int) -> list[int]:
    raw = pre_cfg.get("candidate_fs")
    if raw is None:
        n_values = int(pre_cfg.get("n_candidate_fs", 10))
        maximum = min(500, n_cells)
        raw = np.unique(np.round(np.geomspace(5, max(maximum, 5), n_values)).astype(int))
    result = sorted({int(value) for value in raw if 1 <= int(value) < n_cells})
    if not result:
        raise ValueError("No valid candidate neighborhood sizes for this dataset")
    return result


def suggest_f_value(
    cell_types: pd.Series,
    coords: np.ndarray,
    pre_cfg: Mapping[str, Any],
) -> tuple[int, pd.DataFrame]:
    from sklearn.neighbors import NearestNeighbors

    candidates = candidate_f_values(pre_cfg, len(cell_types))
    max_f = max(candidates)
    # The neighborhood purity diagnostic includes the focal cell.
    model = NearestNeighbors(n_neighbors=max_f, algorithm="auto", metric="minkowski", p=2)
    model.fit(coords)
    distances, indices = model.kneighbors(coords, return_distance=True)
    categorical = cell_types.astype("category")
    codes = categorical.cat.codes.to_numpy()
    n_types = len(categorical.cat.categories)
    rows = np.arange(len(cell_types))
    counts = np.zeros((len(cell_types), n_types), dtype=np.int32)
    previous = 0
    summaries = []
    dominant_frac = float(pre_cfg.get("dominant_frac", 0.9))
    min_types = int(pre_cfg.get("min_types", 2))
    max_pure_fraction = float(pre_cfg.get("max_pure_fraction", 0.5))
    min_multi_fraction = float(pre_cfg.get("min_multi_fraction", 0.7))

    for f_value in candidates:
        for column in range(previous, f_value):
            counts[rows, codes[indices[:, column]]] += 1
        previous = f_value
        dominant = counts.max(axis=1) / float(f_value)
        n_represented = (counts >= 2).sum(axis=1)
        summaries.append(
            {
                "f": f_value,
                "P_pure": float(np.mean(dominant >= dominant_frac)),
                "P_multi": float(np.mean(n_represented >= min_types)),
                "median_radius": float(np.median(distances[:, f_value - 1])),
                "n_cells": len(cell_types),
            }
        )
    summary = pd.DataFrame(summaries)
    valid = summary.loc[
        (summary["P_pure"] <= max_pure_fraction) & (summary["P_multi"] >= min_multi_fraction)
    ]
    if valid.empty:
        fallback = pre_cfg.get("fallback_f")
        if fallback is None:
            raise ValueError(
                "No candidate f passed the neighborhood heuristic. Set "
                "preprocessing.fallback_f or a dataset-specific recommended_f."
            )
        recommended = int(fallback)
    else:
        recommended = int(valid.iloc[0]["f"])
    return recommended, summary


def resolve_recommended_f(
    obs: pd.DataFrame,
    coords: np.ndarray,
    cell_type_col: str,
    pre_cfg: Mapping[str, Any],
) -> Tuple[int, Optional[pd.DataFrame], str]:
    configured = pre_cfg.get("recommended_f")
    if configured is not None:
        value = int(configured)
        source = "config"
        summary = None
    else:
        column = str(pre_cfg.get("recommended_f_col", "recommended_fs"))
        if column in obs:
            observed = pd.Series(obs[column]).dropna().astype(int).unique()
            if len(observed) != 1:
                raise ValueError(
                    f"Expected one unique value in {column!r}; found {observed.tolist()}"
                )
            value = int(observed[0])
            source = f"obs:{column}"
            summary = None
        else:
            value, summary = suggest_f_value(obs[cell_type_col], coords, pre_cfg)
            source = "auto_heuristic"
    if value < 1 or value >= len(obs):
        raise ValueError(f"recommended_f must be between 1 and n_cells-1; got {value}")
    return value, summary, source


def neighborhood_centroid_and_radius(
    coords: np.ndarray, neighbor_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    points = coords[np.asarray(neighbor_indices)]
    centroids = points.mean(axis=1)
    distances = np.linalg.norm(points - centroids[:, None, :], axis=-1)
    radii = np.sqrt(np.mean(distances**2, axis=1))
    return centroids, radii


def derive_global_radius(
    coords: np.ndarray, recommended_f: int
) -> tuple[float, dict[str, Any]]:
    from sklearn.neighbors import NearestNeighbors

    model = NearestNeighbors(
        n_neighbors=recommended_f + 1, algorithm="auto", metric="minkowski", p=2
    )
    model.fit(coords)
    _, indices = model.kneighbors(coords, return_distance=True)
    indices = indices[:, 1:]
    _, radii = neighborhood_centroid_and_radius(coords, indices)
    radius = float(np.mean(radii))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"Derived radius is invalid: {radius}")
    metadata = {
        "recommended_f": int(recommended_f),
        "radius": radius,
        "radius_rule": "mean_of_per_cell_rms_knn_radius",
        "per_cell_radius_min": float(np.min(radii)),
        "per_cell_radius_median": float(np.median(radii)),
        "per_cell_radius_mean": radius,
        "per_cell_radius_max": float(np.max(radii)),
    }
    return radius, metadata


def upstream_style_column_order(
    neighborhood_lists: Sequence[Sequence[int]], cell_types: pd.Series
) -> list[Any]:
    values = cell_types.to_numpy()
    expected = int(cell_types.nunique(dropna=False))
    columns: list[Any] = []
    seen: set[Any] = set()
    for indices in neighborhood_lists:
        order = pd.Series(values[np.asarray(indices, dtype=int)]).value_counts().index
        for value in order:
            if value not in seen:
                seen.add(value)
                columns.append(value)
        if len(columns) == expected:
            break
    if len(columns) != expected:
        missing = [value for value in pd.unique(values) if value not in seen]
        columns.extend(missing)
    return columns


def optimized_radius_features(
    obs_frame: pd.DataFrame,
    coords: np.ndarray,
    cell_type_col: str,
    radius: float,
) -> pd.DataFrame:
    """Exact fixed-radius counts using sparse multiplication.

    This reproduces featurize_samples(..., neighborhood_to_cluster,
    include_anchors=True) while avoiding one pandas value_counts call per cell.
    """
    from scipy.sparse import csr_matrix
    from scipy.spatial import KDTree

    tree = KDTree(coords)
    neighborhoods = tree.query_ball_tree(tree, radius, p=2.0, eps=0.0)
    lengths = np.fromiter((len(item) for item in neighborhoods), dtype=np.int64)
    if np.any(lengths == 0):
        raise RuntimeError("Every anchor should include itself in its radius neighborhood")
    row_ids = np.repeat(np.arange(len(obs_frame), dtype=np.int64), lengths)
    neighbor_ids = np.concatenate(
        [np.asarray(item, dtype=np.int64) for item in neighborhoods]
    )
    adjacency = csr_matrix(
        (np.ones(len(row_ids), dtype=np.int32), (row_ids, neighbor_ids)),
        shape=(len(obs_frame), len(obs_frame)),
    )
    feature_columns = upstream_style_column_order(neighborhoods, obs_frame[cell_type_col])
    code_map = {value: index for index, value in enumerate(feature_columns)}
    cell_codes = np.fromiter(
        (code_map[value] for value in obs_frame[cell_type_col].to_numpy()),
        dtype=np.int64,
        count=len(obs_frame),
    )
    one_hot = csr_matrix(
        (
            np.ones(len(obs_frame), dtype=np.int32),
            (np.arange(len(obs_frame), dtype=np.int64), cell_codes),
        ),
        shape=(len(obs_frame), len(feature_columns)),
    )
    counts = (adjacency @ one_hot).toarray()
    multi_index = pd.MultiIndex.from_arrays(
        [np.repeat("data", len(obs_frame)), obs_frame.index.astype(str)],
        names=[None, None],
    )
    return pd.DataFrame(counts, index=multi_index, columns=feature_columns)


def upstream_radius_features(
    obs_frame: pd.DataFrame,
    cell_type_col: str,
    radius: float,
    n_processes: int,
) -> pd.DataFrame:
    import_spatial_lda()
    from spatial_lda.featurization import featurize_samples, neighborhood_to_cluster

    frame = obs_frame.copy()
    frame["cluster"] = frame[cell_type_col]
    frame["synthetic_anchor"] = True
    return featurize_samples(
        {"data": frame},
        neighborhood_to_cluster,
        radius=radius,
        is_anchor_col="synthetic_anchor",
        x_col="x",
        y_col="y",
        include_anchors=True,
        n_processes=n_processes,
    )


def cache_identity(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    resolved_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    pre_cfg = resolved_cfg.get("preprocessing", {})
    input_files = []
    for key, path in dataset_input_files(dataset_cfg):
        stat = path.stat()
        input_files.append(
            {
                "key": key,
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "dataset_id": dataset_id,
        "input_mode": "sidecar",
        "input_files": input_files,
        "cell_id_col": dataset_cfg.get("cell_id_col", "cell_id"),
        "spatial_key": dataset_cfg["spatial_key"],
        "cell_type_col": dataset_cfg["cell_type_col"],
        "reference_col": dataset_cfg.get("reference_col"),
        "keep_obs_columns": dataset_cfg.get("keep_obs_columns", []),
        "row_operations": dataset_cfg.get("row_operations", {}),
        "preprocessing": pre_cfg,
    }


def identity_hash(identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, default=json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class CachePaths:
    directory: Path
    features: Path
    difference_matrices: Path
    evaluation: Path
    spatial: Path
    metadata: Path


def cache_paths(dataset_output: Path, fingerprint: str) -> CachePaths:
    directory = dataset_output / "cache" / fingerprint
    return CachePaths(
        directory=directory,
        features=directory / "neighborhood_features.pkl",
        difference_matrices=directory / "difference_matrices.pkl",
        evaluation=directory / "evaluation_obs.pkl",
        spatial=directory / "spatial_coordinates.npy",
        metadata=directory / "cache_metadata.json",
    )


def cache_complete(paths: CachePaths, identity: Mapping[str, Any]) -> bool:
    required = [
        paths.features,
        paths.difference_matrices,
        paths.evaluation,
        paths.spatial,
        paths.metadata,
    ]
    if not all(path.exists() for path in required):
        return False
    try:
        metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    except Exception:
        return False
    return metadata.get("identity") == json.loads(json.dumps(identity, default=json_default))


def build_or_load_cache(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    resolved_cfg: Mapping[str, Any],
    dataset_output: Path,
    rebuild: bool,
) -> tuple[CachePaths, dict[str, Any]]:
    identity = cache_identity(dataset_id, dataset_cfg, resolved_cfg)
    fingerprint = identity_hash(identity)
    paths = cache_paths(dataset_output, fingerprint)
    if not rebuild and cache_complete(paths, identity):
        metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
        print(f"{dataset_id}: reusing preprocessing cache {fingerprint}", flush=True)
        return paths, metadata

    started = time.perf_counter()
    print(f"{dataset_id}: building preprocessing cache {fingerprint}", flush=True)
    obs, coords = load_processed_dataset(dataset_id, dataset_cfg)
    cell_type_col = str(dataset_cfg["cell_type_col"])
    reference_col = dataset_cfg.get("reference_col")
    pre_cfg = resolved_cfg.get("preprocessing", {}) or {}
    if not isinstance(pre_cfg, Mapping):
        raise TypeError("preprocessing config must be a mapping")
    recommended_f, f_summary, f_source = resolve_recommended_f(
        obs, coords, cell_type_col, pre_cfg
    )
    radius, radius_metadata = derive_global_radius(coords, recommended_f)

    model_frame = obs.copy()
    model_frame["x"] = coords[:, 0]
    model_frame["y"] = coords[:, 1]
    model_frame["cluster"] = model_frame[cell_type_col]
    model_frame["synthetic_anchor"] = True
    engine = str(pre_cfg.get("feature_engine", "optimized"))
    n_processes = int(pre_cfg.get("n_processes", 1))
    feature_started = time.perf_counter()
    if engine == "optimized":
        features = optimized_radius_features(model_frame, coords, cell_type_col, radius)
    elif engine == "upstream":
        features = upstream_radius_features(
            model_frame, cell_type_col, radius, n_processes=n_processes
        )
    else:
        raise ValueError("preprocessing.feature_engine must be optimized or upstream")
    feature_seconds = time.perf_counter() - feature_started

    expected_ids = model_frame.index.astype(str).to_numpy()
    feature_ids = features.index.get_level_values(1).astype(str).to_numpy()
    if not np.array_equal(feature_ids, expected_ids):
        raise RuntimeError("Neighborhood feature rows do not match filtered cell order")
    if features.isna().any().any():
        raise RuntimeError("Neighborhood feature matrix contains missing values")

    spatial_lda = import_spatial_lda()
    graph_started = time.perf_counter()
    difference_matrices = spatial_lda.featurization.make_merged_difference_matrices(
        features,
        {"data": model_frame},
        x_col="x",
        y_col="y",
        reduce_to_mst=bool(pre_cfg.get("reduce_to_mst", True)),
    )
    graph_seconds = time.perf_counter() - graph_started

    keep_columns = list(
        dict.fromkeys(
            [cell_type_col]
            + ([str(reference_col)] if reference_col is not None else [])
            + [str(value) for value in dataset_cfg.get("keep_obs_columns", [])]
        )
    )
    missing_keep = [column for column in keep_columns if column not in obs]
    if missing_keep:
        raise KeyError(f"keep_obs_columns not found: {missing_keep}")
    evaluation = obs.loc[:, keep_columns].copy()
    evaluation.index = evaluation.index.astype(str)

    paths.directory.mkdir(parents=True, exist_ok=True)
    atomic_pickle(paths.features, features)
    atomic_pickle(paths.difference_matrices, difference_matrices)
    atomic_pickle(paths.evaluation, evaluation)
    with tempfile.NamedTemporaryFile(
        dir=paths.directory, suffix=".tmp.npy", delete=False
    ) as handle:
        tmp_spatial = Path(handle.name)
    try:
        np.save(tmp_spatial, coords)
        os.replace(tmp_spatial, paths.spatial)
    finally:
        safe_unlink(tmp_spatial)
    if f_summary is not None:
        atomic_write_csv(paths.directory / "f_selection_summary.csv", f_summary)

    metadata = {
        "identity": identity,
        "fingerprint": fingerprint,
        "created_at": utc_now(),
        "n_cells": int(len(obs)),
        "n_cell_types": int(obs[cell_type_col].nunique()),
        "cell_type_columns": [str(value) for value in features.columns],
        "feature_engine": engine,
        "recommended_f_source": f_source,
        **radius_metadata,
        "feature_seconds": feature_seconds,
        "graph_seconds": graph_seconds,
        "total_preprocessing_seconds": time.perf_counter() - started,
        "versions": collect_versions(),
    }
    atomic_write_json(paths.metadata, metadata)
    return paths, metadata


def run_directory(
    dataset_output: Path, requested_k: int, difference_penalty: float, seed: int
) -> Path:
    return (
        dataset_output
        / f"n_topics_{requested_k}"
        / f"difference_penalty_{path_number(difference_penalty)}"
        / f"seed_{seed}"
    )


def prediction_column(requested_k: int, difference_penalty: float, seed: int) -> str:
    return (
        f"spatial_lda__k{requested_k}__penalty{path_number(difference_penalty)}__seed{seed}"
    )


def run_is_complete(run_dir: Path, spec: Mapping[str, Any]) -> bool:
    required = [
        "labels.csv.gz",
        "topic_weights.npz",
        "topic_components.csv.gz",
        "versions.json",
    ]
    if spec["save_full_model"]:
        required.append("model.pkl")
    try:
        marker = json.loads((run_dir / "completed.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        return (
            marker.get("status") == "completed"
            and load_yaml(run_dir / "config_used.yaml") == spec
            and all(
                metrics.get(key) == spec[key]
                for key in (
                    "dataset_id",
                    "requested_k",
                    "difference_penalty",
                    "seed",
                    "prediction_column",
                )
            )
            and all(
                (run_dir / name).is_file() and (run_dir / name).stat().st_size
                for name in required
            )
        )
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return False


def train_model(
    features: pd.DataFrame,
    difference_matrices: Mapping[str, Any],
    *,
    requested_k: int,
    difference_penalty: float,
    seed: int,
    solver: Mapping[str, Any],
) -> tuple[Any, str]:
    spatial_lda = import_spatial_lda()
    signature = inspect.signature(spatial_lda.model.train)
    if "difference_penalty" in signature.parameters:
        penalty_parameter = "difference_penalty"
    elif "difference_in_penalty" in signature.parameters:
        penalty_parameter = "difference_in_penalty"
    else:
        raise TypeError(
            "Cannot pass the configured difference penalty to spatial_lda.model.train"
            + str(signature)
        )
    kwargs = {
        "sample_features": features,
        "difference_matrices": difference_matrices,
        penalty_parameter: difference_penalty,
        "n_topics": requested_k,
        "n_parallel_processes": int(solver.get("n_parallel_processes", 1)),
        "verbosity": int(solver.get("verbosity", 1)),
        "n_iters": int(solver.get("n_iters", 3)),
        "max_lda_iter": int(solver.get("max_lda_iter", 5)),
        "max_admm_iter": int(solver.get("max_admm_iter", 15)),
        "max_primal_dual_iter": int(solver.get("max_primal_dual_iter", 400)),
        "max_dirichlet_iter": int(solver.get("max_dirichlet_iter", 20)),
        "max_dirichlet_ls_iter": int(solver.get("max_dirichlet_ls_iter", 10)),
        "primal_dual_mu": float(solver.get("primal_dual_mu", 2)),
        "admm_rho": float(solver.get("admm_rho", 0.1)),
        "primal_tol": float(solver.get("primal_tol", 1e-3)),
        "threshold": solver.get("threshold"),
    }
    kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
    if "random_state" in signature.parameters:
        kwargs["random_state"] = seed
        return spatial_lda.model.train(**kwargs), "upstream_random_state_argument"
    if seed == 0:
        return spatial_lda.model.train(**kwargs), "upstream_hardcoded_seed_0"

    raise ValueError("This spatial-LDA version supports only seed 0.")


def calculate_metrics(reference: Optional[pd.Series], labels: pd.Series) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n_evaluated": int(len(labels)),
        "actual_k": int(labels.nunique()),
    }
    if reference is None:
        return result
    from sklearn.metrics import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        homogeneity_completeness_v_measure,
    )

    valid = reference.notna() & labels.notna()
    y_true = reference.loc[valid].astype(str)
    y_pred = labels.loc[valid].astype(str)
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(y_true, y_pred)
    result.update(
        {
            "n_evaluated": int(valid.sum()),
            "n_reference_classes": int(y_true.nunique()),
            "ARI": float(adjusted_rand_score(y_true, y_pred)),
            "AMI": float(adjusted_mutual_info_score(y_true, y_pred)),
            "homogeneity": float(homogeneity),
            "completeness": float(completeness),
            "v_measure": float(v_measure),
        }
    )
    return result


def worker_main(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    run_dir = Path(spec["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    # logging.basicConfig(force=True) was added in Python 3.8.
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(process)d %(message)s",
    )
    started_at = utc_now()
    total_started = time.perf_counter()
    failure_path = run_dir / "failure.json"
    try:
        seed = int(spec["seed"])
        np.random.seed(seed)
        random.seed(seed)
        with Path(spec["features_path"]).open("rb") as handle:
            features = pickle.load(handle)
        with Path(spec["difference_matrices_path"]).open("rb") as handle:
            difference_matrices = pickle.load(handle)
        evaluation = pd.read_pickle(spec["evaluation_path"])

        fit_started = time.perf_counter()
        model, seed_backend = train_model(
            features,
            difference_matrices,
            requested_k=int(spec["requested_k"]),
            difference_penalty=float(spec["difference_penalty"]),
            seed=seed,
            solver=spec["solver"],
        )
        fit_seconds = time.perf_counter() - fit_started
        weights = model.topic_weights.copy()
        cell_ids = weights.index.get_level_values(1).astype(str)
        if not np.array_equal(cell_ids.to_numpy(), evaluation.index.astype(str).to_numpy()):
            raise RuntimeError("Model topic-weight rows do not align with evaluation cells")
        hard_labels = pd.Series(
            weights.columns[np.argmax(weights.to_numpy(), axis=1)].astype(str),
            index=cell_ids,
            name="label",
        )
        actual_k = int(hard_labels.nunique())
        reference_col = spec.get("reference_col")
        reference = evaluation[str(reference_col)] if reference_col is not None else None
        if reference is not None:
            reference.index = reference.index.astype(str)
        metrics = calculate_metrics(reference, hard_labels)
        prediction = str(spec["prediction_column"])
        labels_frame = pd.DataFrame(
            {
                "cell_id": hard_labels.index,
                "method": METHOD_NAME,
                "dataset_id": spec["dataset_id"],
                "run_name": spec["run_name"],
                "requested_k": int(spec["requested_k"]),
                "actual_k": actual_k,
                "difference_penalty": float(spec["difference_penalty"]),
                "seed": seed,
                "label": hard_labels.to_numpy(),
            }
        )
        atomic_write_csv(run_dir / "labels.csv.gz", labels_frame, compression="gzip")
        atomic_npz(
            run_dir / "topic_weights.npz",
            weights=weights.to_numpy(),
            cell_ids=cell_ids.to_numpy(dtype=str),
            topic_names=weights.columns.to_numpy(dtype=str),
        )
        components = pd.DataFrame(
            model.components_,
            index=[str(value) for value in weights.columns],
            columns=[str(value) for value in features.columns],
        )
        atomic_write_csv(
            run_dir / "topic_components.csv.gz",
            components,
            index=True,
            compression="gzip",
        )
        if bool(spec.get("save_full_model", False)):
            atomic_pickle(run_dir / "model.pkl", model)

        total_seconds = time.perf_counter() - total_started
        metrics_payload = {
            "schema_version": RUN_SCHEMA_VERSION,
            "method": METHOD_NAME,
            "dataset_id": spec["dataset_id"],
            "run_name": spec["run_name"],
            "prediction_column": prediction,
            "requested_k": int(spec["requested_k"]),
            "actual_k": actual_k,
            "difference_penalty": float(spec["difference_penalty"]),
            "seed": seed,
            "seed_backend": seed_backend,
            "fit_seconds": fit_seconds,
            "total_run_seconds": total_seconds,
            "started_at": started_at,
            "finished_at": utc_now(),
            **metrics,
        }
        atomic_write_json(run_dir / "metrics.json", metrics_payload)
        atomic_write_yaml(run_dir / "config_used.yaml", spec)
        atomic_write_json(run_dir / "versions.json", collect_versions())
        safe_unlink(failure_path)
        atomic_write_json(
            run_dir / "completed.json",
            {
                "status": "completed",
                "finished_at": utc_now(),
                "metrics_file": "metrics.json",
                "labels_file": "labels.csv.gz",
            },
        )
        print(
            f"Completed {spec['run_name']} in {total_seconds:.1f}s; actual_k={actual_k}",
            flush=True,
        )
        return 0
    except Exception as error:
        failure = {
            "status": "failed",
            "dataset_id": spec.get("dataset_id"),
            "method": METHOD_NAME,
            "run_name": spec.get("run_name"),
            "requested_k": spec.get("requested_k"),
            "difference_penalty": spec.get("difference_penalty"),
            "seed": spec.get("seed"),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "failed_at": utc_now(),
        }
        atomic_write_json(failure_path, failure)
        logging.exception("Spatial-LDA worker failed")
        return 1


def write_worker_spec(path: Path, spec: Mapping[str, Any]) -> None:
    atomic_write_json(path, spec)


def launch_worker(spec_path: Path, run_log: Path, env: Mapping[str, str]) -> int:
    run_log.parent.mkdir(parents=True, exist_ok=True)
    with run_log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== Worker launched {utc_now()} ===\n")
        handle.flush()
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-spec", str(spec_path)],
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=dict(env),
            check=False,
        )
    return int(completed.returncode)


def make_summary(dataset_output: Path, points: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    records = []
    for point in points:
        run_dir = run_directory(
            dataset_output, point["requested_k"], point["difference_penalty"], point["seed"]
        )
        records.append(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")))
    return (
        pd.DataFrame(records)
        .sort_values(["requested_k", "difference_penalty", "seed"])
        .reset_index(drop=True)
    )


def build_run_spec(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    resolved_cfg: Mapping[str, Any],
    cache: CachePaths,
    dataset_output: Path,
    point: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    requested_k = int(point["requested_k"])
    penalty = float(point["difference_penalty"])
    seed = int(point["seed"])
    run_dir = run_directory(dataset_output, requested_k, penalty, seed)
    run_name = f"k{requested_k}_penalty{canonical_number(penalty)}_seed{seed}"
    solver = copy.deepcopy(dict(resolved_cfg.get("solver", {})))
    execution = resolved_cfg.get("execution", {}) or {}
    if "n_parallel_processes" not in solver:
        solver["n_parallel_processes"] = int(execution.get("n_parallel_processes_per_run", 1))
    spec = {
        "schema_version": RUN_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "method": METHOD_NAME,
        "dataset_id": dataset_id,
        "input_mode": "sidecar",
        "input_files": {key: str(path) for key, path in dataset_input_files(dataset_cfg)},
        "source_h5ad": (
            str(Path(str(dataset_cfg["input_h5ad"])).expanduser().resolve())
            if dataset_cfg.get("input_h5ad") is not None
            else None
        ),
        "spatial_key": dataset_cfg["spatial_key"],
        "cell_type_col": dataset_cfg["cell_type_col"],
        "reference_col": dataset_cfg.get("reference_col"),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "prediction_column": prediction_column(requested_k, penalty, seed),
        "requested_k": requested_k,
        "difference_penalty": penalty,
        "seed": seed,
        "solver": solver,
        "features_path": str(cache.features),
        "difference_matrices_path": str(cache.difference_matrices),
        "evaluation_path": str(cache.evaluation),
        "save_full_model": bool(
            (resolved_cfg.get("output", {}) or {}).get("save_full_model", False)
        ),
    }
    return run_dir, spec


def run_dataset_grid(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    resolved_cfg: Mapping[str, Any],
    cache: CachePaths,
    dataset_output: Path,
    *,
    resume: bool,
    continue_on_error: bool,
    max_concurrent: int,
) -> tuple[int, int, int]:
    points = resolve_grid(resolved_cfg)
    pending: list[tuple[Path, Path]] = []
    skipped = 0
    for point in points:
        run_dir, spec = build_run_spec(
            dataset_id, dataset_cfg, resolved_cfg, cache, dataset_output, point
        )
        if resume and run_is_complete(run_dir, spec):
            skipped += 1
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        # Invalidate the previous run before replacing any of its artifacts.
        safe_unlink(run_dir / "completed.json")
        spec_path = run_dir / "worker_spec.json"
        write_worker_spec(spec_path, spec)
        pending.append((spec_path, run_dir / "run.log"))

    print(
        f"{dataset_id}: {len(points)} planned, {skipped} complete, "
        f"{len(pending)} to run; max_concurrent={max_concurrent}",
        flush=True,
    )
    if not pending:
        return len(points), skipped, 0

    execution = resolved_cfg.get("execution", {}) or {}
    blas_threads = int(execution.get("blas_threads_per_run", 1))
    worker_env = os.environ.copy()
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        worker_env[variable] = str(blas_threads)
    worker_env["PYTHONNOUSERSITE"] = "1"

    failures = 0
    iterator = iter(pending)
    active: dict[concurrent.futures.Future[int], tuple[Path, Path]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as pool:
        for _ in range(min(max_concurrent, len(pending))):
            item = next(iterator, None)
            if item is None:
                break
            spec_path, log_path = item
            active[pool.submit(launch_worker, spec_path, log_path, worker_env)] = item

        stop_submitting = False
        while active:
            done, _ = concurrent.futures.wait(
                active, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                spec_path, log_path = active.pop(future)
                try:
                    return_code = future.result()
                except Exception as error:
                    return_code = 1
                    print(f"Worker launch failed for {spec_path}: {error}", file=sys.stderr)
                if return_code != 0:
                    failures += 1
                    print(f"FAILED: {spec_path.parent}; see {log_path}", file=sys.stderr)
                    if not continue_on_error:
                        stop_submitting = True
                else:
                    print(f"Completed: {spec_path.parent}", flush=True)
                if not stop_submitting:
                    item = next(iterator, None)
                    if item is not None:
                        next_spec, next_log = item
                        active[
                            pool.submit(launch_worker, next_spec, next_log, worker_env)
                        ] = item
    return len(points), skipped, failures


def main():
    if sys.argv[1:2] == ["--worker-spec"] and len(sys.argv) == 3:
        return worker_main(Path(sys.argv[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    parser.add_argument("--max-concurrent-runs", type=int, help="Number of simultaneous fits")
    args = parser.parse_args()
    dataset, source, output, method, cfg = plan(args)
    validate_method_config(method)
    points = resolve_grid(method)
    if args.max_concurrent_runs is not None:
        if args.max_concurrent_runs < 1:
            parser.error("--max-concurrent-runs must be positive")
        method["execution"]["max_concurrent_runs"] = args.max_concurrent_runs
    execution = method["execution"]
    print(f"{dataset}: {len(points)} fits in {output}")
    print("Topics:", sorted({p["requested_k"] for p in points}))
    print("Difference penalties:", sorted({p["difference_penalty"] for p in points}))
    if args.dry_run:
        return 0
    provenance = output / "inputs" / "source.json"
    if not provenance.is_file():
        parser.error("First run prepare.py for this dataset in the CTMap environment.")
    if json.loads(provenance.read_text()) != source_info(source):
        parser.error("The input changed. Prepare and fit with a new --output-root.")
    import_spatial_lda()
    cache, _ = build_or_load_cache(dataset, cfg, method, output, rebuild=False)
    atomic_write_yaml(output / "resolved_method_config.yaml", method)
    atomic_write_yaml(output / "resolved_dataset_config.yaml", cfg)
    safe_unlink(output / "summary.csv")
    planned, skipped, failures = run_dataset_grid(
        dataset,
        cfg,
        method,
        cache,
        output,
        resume=True,
        continue_on_error=bool(execution["continue_on_error"]),
        max_concurrent=int(execution["max_concurrent_runs"]),
    )
    if not failures:
        atomic_write_csv(output / "summary.csv", make_summary(output, points))
    print(f"{dataset}: {planned} planned, {skipped} reused, {failures} failed.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
