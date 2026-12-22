"""Infer one zero-shot Novae prototype hierarchy and export its observed cuts."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


METHOD_NAME = "novae"
CACHE_FORMAT_VERSION = 1
LEAVES_COLUMN = "novae_leaves"


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML or JSON mapping."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required for YAML configuration files. "
                "Install it with `python -m pip install pyyaml`."
            ) from exc
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return value


def unwrap_method_config(raw: dict[str, Any]) -> dict[str, Any]:
    for key in (METHOD_NAME, "method"):
        value = raw.get(key)
        if isinstance(value, dict):
            return dict(value)
    return dict(raw)


def dataset_input_path(cfg: Mapping[str, Any]) -> Path:
    value = cfg.get("path", cfg.get("adata", cfg.get("input_path")))
    if not value:
        raise KeyError("Dataset configuration needs `path`, `adata`, or `input_path`")
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def safe_name(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_.-")
    return cleaned or "novae"


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(jsonable(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(temp_name, index=False)
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy", dir=path.parent)
    os.close(fd)
    try:
        with open(temp_name, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        with open(temp_name, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temp_name, path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(f"novae.{safe_name(log_path.parent.name)}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def validate_method_config(cfg: Mapping[str, Any]) -> None:
    if bool(cfg.get("fine_tune", False)):
        raise ValueError("Novae requires fine_tune: false")
    if not bool(cfg.get("zero_shot", True)):
        raise ValueError("Novae requires zero_shot: true")
    for forbidden in ("ks", "levels", "resolutions", "resolution_grid", "seed_grid", "seeds"):
        value = cfg.get(forbidden)
        if value not in (None, "", [], {}):
            raise ValueError(
                f"`{forbidden}` is not a valid Novae grid setting in this runner. "
                "Use min_domains/max_domains only to control exported tree cuts."
            )
    min_domains = int(cfg.get("min_domains", 2))
    max_domains = int(cfg.get("max_domains", 120))
    if min_domains < 1 or max_domains < min_domains:
        raise ValueError("Require 1 <= min_domains <= max_domains")
    if not cfg.get("model_name"):
        raise KeyError("Novae method configuration requires `model_name`")
    if not cfg.get("output_root"):
        raise KeyError("Novae method configuration requires `output_root`")


def inference_signature(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    method_cfg: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    path = dataset_input_path(dataset_cfg)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    payload = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "dataset_id": dataset_id,
        "input": {
            "path": str(path),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "model_name": dataset_cfg.get("model_name", method_cfg["model_name"]),
        "zero_shot": True,
        "fine_tune": False,
        "reference": dataset_cfg.get("reference", method_cfg.get("reference", "all")),
        "fixed_seed": int(method_cfg.get("seed", 0)),
        "preprocessing": {
            "normalize_total": dataset_cfg.get(
                "normalize_total", method_cfg.get("normalize_total")
            ),
            "log1p": bool(dataset_cfg.get("log1p", method_cfg.get("log1p", False))),
        },
        "spatial": {
            "spatial_key": dataset_cfg.get(
                "spatial_key", method_cfg.get("spatial_key", "spatial")
            ),
            "slide_key": dataset_cfg.get("slide_key", method_cfg.get("slide_key")),
            "radius": dataset_cfg.get("radius", method_cfg.get("radius")),
            "scale_to_microns": dataset_cfg.get(
                "scale_to_microns", method_cfg.get("scale_to_microns")
            ),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20], payload


def dataset_root(method_cfg: Mapping[str, Any], dataset_id: str) -> Path:
    root = Path(os.path.expandvars(os.path.expanduser(str(method_cfg["output_root"]))))
    method_subdir = str(method_cfg.get("method_subdir", METHOD_NAME)).strip("/")
    return (root / method_subdir / safe_name(dataset_id)).resolve()


def cache_paths(shared_dir: Path) -> dict[str, Path]:
    return {
        "leaves": shared_dir / "leaf_assignments.csv",
        "prototypes": shared_dir / "prototypes.npy",
        "hierarchy": shared_dir / "hierarchy.npz",
        "latent": shared_dir / "novae_latent.npy",
        "metadata": shared_dir / "inference_metadata.json",
        "success": shared_dir / "_INFERENCE_SUCCESS.json",
        "results_h5ad": shared_dir / "novae_results.h5ad",
    }


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def valid_cache(paths: Mapping[str, Path], signature: str) -> bool:
    metadata = read_json(paths["metadata"])
    success = read_json(paths["success"])
    required = (paths["leaves"], paths["prototypes"], paths["hierarchy"])
    return (
        metadata is not None
        and success is not None
        and metadata.get("inference_signature") == signature
        and success.get("inference_signature") == signature
        and all(path.is_file() for path in required)
    )


def parse_leaf_indices(leaves: pd.Series) -> np.ndarray:
    indices = np.full(len(leaves), -1, dtype=np.int64)
    for position, value in enumerate(leaves.array):
        if pd.isna(value):
            continue
        match = re.fullmatch(r"[A-Za-z]?(\d+)", str(value))
        if not match:
            raise ValueError(f"Unexpected Novae leaf label: {value!r}")
        indices[position] = int(match.group(1))
    return indices


def find_level_for_k(clusters_levels: np.ndarray, active_leaves: np.ndarray, k: int) -> int:
    if active_leaves.size == 0:
        raise ValueError("No valid Novae prototype leaves were assigned")
    if k > active_leaves.size:
        raise ValueError(
            f"Requested {k} domains but only {active_leaves.size} prototype leaves are represented"
        )
    for level in range(1, clusters_levels.shape[0]):
        if np.unique(clusters_levels[-level, active_leaves]).size == k:
            return level
    if k == active_leaves.size:
        return clusters_levels.shape[0]
    raise ValueError(f"Could not find a hierarchy level with exactly {k} observed domains")


def cut_hierarchy(
    leaves: pd.Series,
    clusters_levels: np.ndarray,
    requested_k: int,
) -> tuple[pd.Series, int, int]:
    leaf_indices = parse_leaf_indices(leaves)
    valid = leaf_indices >= 0
    active = np.unique(leaf_indices[valid])
    if active.size and int(active.max()) >= clusters_levels.shape[1]:
        raise ValueError("Leaf index exceeds the cached hierarchy width")
    level = find_level_for_k(clusters_levels, active, requested_k)
    row = clusters_levels[0] if level == clusters_levels.shape[0] else clusters_levels[-level]
    labels = np.empty(len(leaves), dtype=object)
    labels[:] = pd.NA
    labels[valid] = [f"D{int(value)}" for value in row[leaf_indices[valid]]]
    series = pd.Series(labels, index=leaves.index, name="cluster", dtype="string")
    actual_k = int(series.nunique(dropna=True))
    if actual_k != requested_k:
        raise RuntimeError(f"Hierarchy cut requested k={requested_k}, produced k={actual_k}")
    return series, level, actual_k


def load_cached_state(
    paths: Mapping[str, Path],
) -> tuple[pd.Series, np.ndarray, dict[str, Any]]:
    frame = pd.read_csv(
        paths["leaves"], dtype="string", keep_default_na=False, na_values={"novae_leaf": [""]}
    )
    if list(frame.columns) != ["cell_id", "novae_leaf"]:
        raise ValueError(f"Malformed cached leaves file: {paths['leaves']}")
    if frame["cell_id"].duplicated().any() or frame["cell_id"].eq("").any():
        raise ValueError("Cached cell identifiers are not unique")
    leaves = pd.Series(
        frame["novae_leaf"].array, index=frame["cell_id"].astype(str), name=LEAVES_COLUMN
    )
    with np.load(paths["hierarchy"], allow_pickle=False) as archive:
        clusters_levels = np.asarray(archive["clusters_levels"])
    metadata = read_json(paths["metadata"])
    if metadata is None:
        raise ValueError(f"Malformed cache metadata: {paths['metadata']}")
    return leaves, clusters_levels, metadata


def export_cuts(
    dataset_id: str,
    root: Path,
    leaves: pd.Series,
    clusters_levels: np.ndarray,
    inference_metadata: Mapping[str, Any],
    min_domains: int,
    max_domains: int,
    resume: bool,
    force_outputs: bool,
    cache_reused: bool,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[int, pd.Series]]:
    rows: list[dict[str, Any]] = []
    all_labels: dict[int, pd.Series] = {}
    signature = str(inference_metadata["inference_signature"])
    inference_seconds = float(inference_metadata.get("inference_runtime_seconds", np.nan))
    for k in range(min_domains, max_domains + 1):
        start = time.time()
        labels, tree_level, actual_k = cut_hierarchy(leaves, clusters_levels, k)
        all_labels[k] = labels
        k_dir = root / f"k_{k}"
        labels_path = k_dir / "labels.csv"
        metadata_path = k_dir / "run_metadata.json"
        success_path = k_dir / "_SUCCESS.json"
        existing_success = read_json(success_path)
        can_skip = (
            resume
            and not force_outputs
            and labels_path.is_file()
            and metadata_path.is_file()
            and existing_success is not None
            and existing_success.get("inference_signature") == signature
            and int(existing_success.get("requested_k", -1)) == k
        )
        if not can_skip:
            # A success marker is written last. Remove any stale marker before
            # replacing the corresponding output files.
            with contextlib.suppress(FileNotFoundError):
                success_path.unlink()
            output = pd.DataFrame(
                {"cell_id": labels.index.astype(str), "cluster": labels.array}
            )
            atomic_write_csv(labels_path, output)
            cut_seconds = time.time() - start
            run_metadata = {
                "method": METHOD_NAME,
                "dataset_id": dataset_id,
                "requested_k": k,
                "actual_k": actual_k,
                "tree_level": tree_level,
                "derived_from": "one shared Novae prototype hierarchy",
                "inference_signature": signature,
                "inference_runtime_seconds": inference_seconds,
                "cut_runtime_seconds": cut_seconds,
                "cache_reused": cache_reused,
                "labels_path": str(labels_path),
                "status": "complete",
            }
            atomic_write_json(metadata_path, run_metadata)
            atomic_write_json(success_path, run_metadata)
            logger.info("Exported exact hierarchy cut k=%d", k)
        else:
            previous = read_json(metadata_path) or {}
            cut_seconds = float(previous.get("cut_runtime_seconds", time.time() - start))
            logger.info("Resume: keeping completed hierarchy cut k=%d", k)
        rows.append(
            {
                "method": METHOD_NAME,
                "dataset_id": dataset_id,
                "requested_k": k,
                "actual_k": actual_k,
                "tree_level": tree_level,
                "status": "complete",
                "inference_signature": signature,
                "inference_runtime_seconds": inference_seconds,
                "cut_runtime_seconds": cut_seconds,
                "cache_reused": cache_reused,
                "labels_path": str(labels_path),
            }
        )
    summary = pd.DataFrame(rows).sort_values("requested_k").reset_index(drop=True)
    atomic_write_csv(root / "summary.csv", summary)
    return summary, all_labels


def ensure_spatial(adata: Any, spatial_key: str) -> None:
    if spatial_key not in adata.obsm:
        raise KeyError(
            f"obsm key {spatial_key!r} not found. Available obsm keys: {list(adata.obsm.keys())}"
        )
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(
            f"adata.obsm[{spatial_key!r}] must be n_cells x >=2; got {coords.shape}"
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ValueError("Filter cells with nonfinite coordinates before benchmarking")
    adata.obsm["spatial"] = coords[:, :2].astype(float, copy=False)


def set_fixed_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        import lightning as L

        L.seed_everything(seed, workers=True)
    except Exception:
        pass


def write_results_h5ad(
    output_path: Path,
    input_path: Path,
    all_labels: Mapping[int, pd.Series],
    latent_path: Path,
    adata: Any | None,
    logger: logging.Logger,
) -> None:
    import scanpy as sc

    if adata is None:
        logger.info("Re-reading input to regenerate the optional results h5ad")
        adata = sc.read_h5ad(input_path)
    expected = pd.Index(next(iter(all_labels.values())).index.astype(str))
    observed = pd.Index(adata.obs_names.astype(str))
    if not observed.equals(expected):
        raise ValueError("Input cell order no longer matches cached Novae leaf assignments")
    for k, labels in all_labels.items():
        adata.obs[f"novae_k{k}"] = pd.Categorical(labels.astype(object))
    if latent_path.is_file() and "novae_latent" not in adata.obsm:
        latent = np.load(latent_path, mmap_mode="r")
        if latent.shape[0] == adata.n_obs:
            adata.obsm["novae_latent"] = np.asarray(latent)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".h5ad", dir=output_path.parent
    )
    os.close(fd)
    try:
        adata.write_h5ad(temp_name)
        os.replace(temp_name, output_path)
    except Exception:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)
        raise


def run_inference(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    method_cfg: Mapping[str, Any],
    signature: str,
    signature_payload: Mapping[str, Any],
    paths: Mapping[str, Path],
    gpu: str | None,
    logger: logging.Logger,
) -> tuple[pd.Series, np.ndarray, dict[str, Any], Any]:
    # Invalidate the cache before doing any work. This prevents a prior success
    # marker from making an interrupted explicit rebuild look complete.
    with contextlib.suppress(FileNotFoundError):
        paths["success"].unlink()
    # CUDA_VISIBLE_DEVICES must be set before importing torch.
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scanpy as sc
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Novae inference requires a CUDA GPU, but torch.cuda.is_available() is False. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )
    import novae

    seed = int(method_cfg.get("seed", 0))
    set_fixed_seed(seed, torch)
    input_path = dataset_input_path(dataset_cfg)
    start = time.time()
    logger.info("Loading %s", input_path)
    adata = sc.read_h5ad(input_path)
    if not adata.obs_names.is_unique:
        raise ValueError("AnnData obs_names must be unique")
    spatial_key = str(
        dataset_cfg.get("spatial_key", method_cfg.get("spatial_key", "spatial"))
    )
    ensure_spatial(adata, spatial_key)

    normalize_total = dataset_cfg.get("normalize_total", method_cfg.get("normalize_total"))
    if normalize_total not in (None, "", 0, 0.0):
        logger.info("Normalizing total counts to %s", normalize_total)
        sc.pp.normalize_total(adata, target_sum=float(normalize_total))
    if bool(dataset_cfg.get("log1p", method_cfg.get("log1p", False))):
        logger.info("Applying log1p")
        sc.pp.log1p(adata)

    cell_type_key = dataset_cfg.get("cell_type_key", method_cfg.get("cell_type_key"))
    if cell_type_key:
        if cell_type_key not in adata.obs:
            raise KeyError(f"cell_type_key {cell_type_key!r} not found in adata.obs")
        adata.uns["novae_cell_type_key"] = str(cell_type_key)

    scale = dataset_cfg.get("scale_to_microns", method_cfg.get("scale_to_microns"))
    if scale not in (None, ""):
        novae.settings.scale_to_microns = float(scale)
        logger.info("Set novae.settings.scale_to_microns=%s", scale)

    neighbor_kwargs: dict[str, Any] = {}
    radius = dataset_cfg.get("radius", method_cfg.get("radius"))
    slide_key = dataset_cfg.get("slide_key", method_cfg.get("slide_key"))
    if radius not in (None, ""):
        neighbor_kwargs["radius"] = float(radius)
    if slide_key not in (None, ""):
        if str(slide_key) not in adata.obs:
            raise KeyError(f"slide_key {slide_key!r} not found in adata.obs")
        neighbor_kwargs["slide_key"] = str(slide_key)
    logger.info("Computing Novae spatial neighbors")
    novae.spatial_neighbors(adata, **neighbor_kwargs)

    model_name = str(dataset_cfg.get("model_name", method_cfg["model_name"]))
    reference = dataset_cfg.get("reference", method_cfg.get("reference", "all"))
    num_workers = int(dataset_cfg.get("num_workers", method_cfg.get("num_workers", 8)))
    logger.info("Loading pretrained model %s", model_name)
    model = novae.Novae.from_pretrained(model_name)
    logger.info("Computing one fixed zero-shot representation/prototype inference")
    model.compute_representations(
        adata,
        zero_shot=True,
        reference=reference,
        accelerator="cuda",
        num_workers=num_workers,
    )
    if LEAVES_COLUMN not in adata.obs:
        raise KeyError(f"Novae did not create adata.obs[{LEAVES_COLUMN!r}]")

    # The model computes and caches this hierarchy on its first access.
    logger.info("Building one full cosine/average-linkage prototype hierarchy")
    clustering = model.swav_head.clustering
    clusters_levels = np.asarray(model.swav_head.clusters_levels)
    prototypes = model.swav_head._prototypes.detach().cpu().numpy()
    children = np.asarray(clustering.children_)
    distances = np.asarray(getattr(clustering, "distances_", np.empty(0, dtype=float)))

    leaves = pd.Series(
        adata.obs[LEAVES_COLUMN].astype("string").array,
        index=adata.obs_names.astype(str),
        name=LEAVES_COLUMN,
    )
    leaves_frame = pd.DataFrame(
        {"cell_id": leaves.index.astype(str), "novae_leaf": leaves.array}
    )
    atomic_write_csv(paths["leaves"], leaves_frame)
    atomic_save_npy(paths["prototypes"], prototypes)
    atomic_save_npz(
        paths["hierarchy"],
        children=children,
        distances=distances,
        clusters_levels=clusters_levels,
    )
    if bool(method_cfg.get("cache_latent", True)):
        latent = np.asarray(adata.obsm["novae_latent"])
        atomic_save_npy(paths["latent"], latent)

    runtime = time.time() - start
    metadata = {
        "method": METHOD_NAME,
        "dataset_id": dataset_id,
        "inference_signature": signature,
        "signature_payload": signature_payload,
        "fixed_pipeline": {"zero_shot": True, "fine_tune": False, "seed": seed},
        "model_name": model_name,
        "reference": reference,
        "num_cells": int(adata.n_obs),
        "num_genes": int(adata.n_vars),
        "num_prototypes": int(prototypes.shape[0]),
        "prototype_dimension": int(prototypes.shape[1]),
        "num_active_leaves": int(leaves.nunique(dropna=True)),
        "hierarchy": {
            "algorithm": "sklearn.cluster.AgglomerativeClustering",
            "metric": "cosine",
            "linkage": "average",
            "compute_full_tree": True,
        },
        "inference_runtime_seconds": runtime,
        "gpu": str(gpu),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "versions": {
            "python": sys.version.split()[0],
            "novae": getattr(novae, "__version__", package_version("novae")),
            "torch": torch.__version__,
            "scanpy": package_version("scanpy"),
            "anndata": package_version("anndata"),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": package_version("scikit-learn"),
        },
        "artifacts": {key: str(value) for key, value in paths.items()},
        "status": "complete",
    }
    atomic_write_json(paths["metadata"], metadata)
    atomic_write_json(
        paths["success"],
        {
            "status": "complete",
            "dataset_id": dataset_id,
            "inference_signature": signature,
            "completed_at_unix": time.time(),
        },
    )
    logger.info("Finished shared Novae inference in %.2f minutes", runtime / 60)
    return leaves, clusters_levels, metadata, adata


def run_dataset(
    dataset_id: str,
    dataset_cfg: Mapping[str, Any],
    method_cfg: Mapping[str, Any],
    args: argparse.Namespace,
) -> None:
    root = dataset_root(method_cfg, dataset_id)
    shared = root / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(root / "run.log")
    completion_path = root / "_SUCCESS.json"
    previous = read_json(completion_path) or {}
    signature, signature_payload = inference_signature(dataset_id, dataset_cfg, method_cfg)
    paths = cache_paths(shared)
    min_domains = int(method_cfg.get("min_domains", 2))
    max_domains = int(method_cfg.get("max_domains", 120))
    logger.info("Dataset=%s inference_signature=%s", dataset_id, signature)
    logger.info(
        "Fixed run: zero_shot=true, fine_tune=false; exporting exact cuts k=%d..%d",
        min_domains,
        max_domains,
    )

    cache_reused = bool(
        args.resume and not args.rebuild_cache and valid_cache(paths, signature)
    )
    prior = read_json(paths["metadata"])
    if prior and prior.get("inference_signature") != signature:
        raise ValueError(
            "The output directory contains a different inference. Use a fresh --output-root."
        )
    if previous and (
        int(previous["min_domains"]) < min_domains
        or int(previous["max_domains"]) > max_domains
    ):
        raise ValueError(
            "Narrowing the range would mix old and new cuts. Use a fresh --output-root."
        )
    completion_path.unlink(missing_ok=True)
    adata = None
    if cache_reused:
        logger.info("Resume: reusing cached leaves, prototypes, and full hierarchy")
        leaves, clusters_levels, inference_metadata = load_cached_state(paths)
    else:
        if args.resume and paths["metadata"].exists() and not args.rebuild_cache:
            logger.info("Existing cache is incomplete or stale; rebuilding it")
        leaves, clusters_levels, inference_metadata, adata = run_inference(
            dataset_id=dataset_id,
            dataset_cfg=dataset_cfg,
            method_cfg=method_cfg,
            signature=signature,
            signature_payload=signature_payload,
            paths=paths,
            gpu=args.gpu,
            logger=logger,
        )

    represented = int(leaves.nunique(dropna=True))
    if represented < min_domains:
        raise ValueError(
            f"Only {represented} prototypes are represented, below k={min_domains}"
        )
    if represented < max_domains:
        logger.warning(
            "Only %d prototypes are represented. No cuts above this level are available.",
            represented,
        )
    summary, all_labels = export_cuts(
        dataset_id=dataset_id,
        root=root,
        leaves=leaves,
        clusters_levels=clusters_levels,
        inference_metadata=inference_metadata,
        min_domains=min_domains,
        max_domains=min(max_domains, represented),
        resume=args.resume,
        force_outputs=args.force_outputs or not cache_reused,
        cache_reused=cache_reused,
        logger=logger,
    )

    if bool(method_cfg.get("save_results_h5ad", True)):
        if (
            args.force_outputs
            or not cache_reused
            or not paths["results_h5ad"].is_file()
            or previous.get("min_domains") != min_domains
            or previous.get("max_domains") != max_domains
        ):
            write_results_h5ad(
                output_path=paths["results_h5ad"],
                input_path=dataset_input_path(dataset_cfg),
                all_labels=all_labels,
                latent_path=paths["latent"],
                adata=adata,
                logger=logger,
            )
            logger.info("Wrote %s", paths["results_h5ad"])
        else:
            logger.info("Resume: keeping %s", paths["results_h5ad"])

    completion = {
        "status": "complete",
        "method": METHOD_NAME,
        "dataset_id": dataset_id,
        "inference_signature": signature,
        "min_domains": min_domains,
        "max_domains": max_domains,
        "largest_realized_k": int(summary["actual_k"].max()),
        "num_exported_cuts": int(len(summary)),
        "shared_inference_reused": cache_reused,
        "completed_at_unix": time.time(),
    }
    atomic_write_json(completion_path, completion)
    logger.info("Dataset %s complete", dataset_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("simulation", "brain"))
    parser.add_argument("--seed", type=int, help="Simulation dataset seed (default 153)")
    parser.add_argument("--input", type=Path, help="Input H5AD instead of the default path")
    parser.add_argument(
        "--output-root", type=Path, help="Parent directory for method outputs"
    )
    parser.add_argument("--config", type=Path, help="Custom method YAML")
    parser.add_argument("--gpu", help="CUDA device ID (defaults to the visible device)")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show inputs and settings without fitting"
    )
    parser.add_argument(
        "--rebuild-cache", action="store_true", help="Regenerate cached representations"
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--force-outputs", action="store_true", help="Rewrite cuts for a cached tree"
    )
    args = parser.parse_args()
    if args.study == "brain":
        if args.seed is not None:
            parser.error("--seed is only valid for simulations")
        dataset_id = "zhuang_abca_3"
        default_path = Path("data/brain.h5ad")
    else:
        seed = 153 if args.seed is None else args.seed
        if seed < 0:
            parser.error("--seed must be nonnegative")
        dataset_id = f"sim_hierarchical_sc3_new_v2_2.0_seed_{seed}"
        default_path = Path("data/simulation") / f"{dataset_id}.h5ad"
    input_path = (args.input or default_path).expanduser().resolve()
    if not args.dry_run and not input_path.is_file():
        parser.error(f"Missing input file: {input_path}")
    cfg_path = (
        args.config
        or Path(__file__).resolve().parents[1] / args.study / f"{METHOD_NAME}.yaml"
    )
    method_cfg = unwrap_method_config(load_config(cfg_path))
    method_cfg.setdefault("min_domains", 2)
    method_cfg.setdefault("max_domains", 5 if args.study == "simulation" else 120)
    if args.output_root:
        method_cfg["output_root"] = str(args.output_root)
    dataset_cfg = {"path": str(input_path), "spatial_key": "spatial"}
    if args.dry_run:
        print("Input:", input_path, "(found)" if input_path.is_file() else "(missing)")
    if args.study == "brain":
        dataset_cfg["cell_type_key"] = "supertype"
    validate_method_config(method_cfg)
    if args.dry_run:
        print("Output:", dataset_root(method_cfg, dataset_id))
        print("Pretrained model:", method_cfg["model_name"])
        print(f"Requested cuts: {method_cfg['min_domains']}..{method_cfg['max_domains']}")
        return 0
    run_dataset(dataset_id, dataset_cfg, method_cfg, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
