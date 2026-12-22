"""Read completed BANKSY, CellCharter, spaGCN and spaLDA checkpoints by cell ID."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from zipfile import BadZipFile

import numpy as np
import pandas as pd


@dataclass
class FlatRun:
    run_id: str
    source: Path
    labels: pd.Series | None
    parameters: dict
    requested_k: int | None
    error: str | None = None


# Glob completion markers rather than cached labels or combined summary tables.
_COMPLETION_GLOBS = {
    "banksy": ("runs/**/DONE",),
    "banksy_ct": ("k_geom_*/lambda_*/resolution_*/seed_*/DONE",),
    "cellcharter": ("variants/*/n_layers_*/k_*/seed_*/SUCCESS",),
    "cellcharter_ct": ("n_layers_*/k_*/seed_*/SUCCESS",),
    "spagcn": ("p_*/resolution_*/seed_*/metrics.json",),
    "spatial_lda": (
        "n_topics_*/difference_penalty_*/seed_*/completed.json",
        "profiles/*/n_topics_*/difference_penalty_*/seed_*/completed.json",
    ),
}
_PARAMETER_KEYS = {
    "banksy": (
        "preprocessing_id", "max_m", "k_geom", "lambda", "nbr_weight_decay",
        "variance_balance", "pca_dim", "pca_seed", "leiden_nn", "resolution",
        "seed", "num_iterations", "shared_nn_max_rank", "shared_nn_min_shared_nbrs",
        "nn_algorithm",
    ),
    "banksy_ct": ("k_geom", "lambda", "resolution", "seed"),
    "cellcharter": (
        "variant", "n_layers", "requested_k", "seed", "aggregation",
        "distance_percentile", "covariance_type", "init_strategy",
        "convergence_tolerance", "covariance_regularization", "batch_size",
        "embedding_fingerprint", "graph_fingerprint", "representation_fingerprint",
    ),
    "cellcharter_ct": ("n_layers", "requested_k", "seed", "covariance_type"),
    "spagcn": ("p", "l", "resolution", "seed"),
    "spatial_lda": ("requested_k", "difference_penalty", "seed"),
}


def _metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return metadata


def _labels_file(directory: Path, method: str) -> Path:
    if method in {"cellcharter", "cellcharter_ct"}:
        return directory / "labels.npz"
    compressed = directory / "labels.csv.gz"
    plain = directory / "labels.csv"
    return plain if not compressed.is_file() and plain.is_file() else compressed


def _read_labels(path: Path) -> pd.Series:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            ids, values = archive["obs_names"], archive["labels"]
            if ids.ndim != 1 or values.ndim != 1 or len(ids) != len(values):
                raise ValueError("obs_names and labels must be equal-length vectors")
            if pd.isna(ids).any():
                raise ValueError("Missing cell IDs")
            # npz files may contain Unicode or bytes, and older numeric arrays
            # can contain NaN. Keep missing labels available for coverage checks.
            valid = ~pd.isna(values)
            labels = pd.Series(pd.NA, index=ids.astype(str), dtype="string", name="label")
            labels.iloc[valid] = values[valid].astype(str)
    else:
        table = pd.read_csv(
            path, usecols=["cell_id", "label"], dtype=str, keep_default_na=False
        )
        labels = table.set_index("cell_id")["label"]
    if labels.empty or (labels.index == "").any():
        raise ValueError("Empty prediction table or cell IDs")
    labels = labels.mask(labels.eq(""), pd.NA)
    if labels.index.has_duplicates:
        raise ValueError("Duplicate cell IDs in prediction")
    labels.index.name = "cell_id"
    return labels


def iter_flat_runs(method: str, dataset_dir: Path) -> Iterator[FlatRun]:
    """Yield one record per completed fit, including a diagnostic if unreadable."""
    dataset_dir = Path(dataset_dir)
    for pattern in _COMPLETION_GLOBS[method]:
        for marker in sorted(dataset_dir.glob(pattern)):
            directory = marker.parent
            run_id = directory.relative_to(dataset_dir).as_posix()
            source = _labels_file(directory, method)
            parameters = {}
            requested_k = None
            try:
                metadata_name = "metadata.json" if method.startswith("banksy") else "metrics.json"
                metadata = _metadata(directory / metadata_name)
                if method == "spatial_lda":
                    status = _metadata(marker).get("status")
                else:
                    status = metadata.get("status")
                expected = "success" if method.startswith("cellcharter") else "completed"
                if status != expected:
                    if status in {"failed", "error", "running", "pending", "skipped"}:
                        continue
                    raise ValueError(f"Expected status {expected!r}, found {status!r}")
                parameters = {key: metadata[key] for key in _PARAMETER_KEYS[method] if key in metadata}
                if method in {"cellcharter", "cellcharter_ct", "spatial_lda"}:
                    requested_k = int(metadata["requested_k"])
                labels = _read_labels(source)
            except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile) as exc:
                yield FlatRun(run_id, source, None, parameters, requested_k,
                              f"{type(exc).__name__}: {exc}")
                continue
            yield FlatRun(run_id, source, labels, parameters, requested_k)
