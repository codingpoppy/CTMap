"""Run a resumable BANKSY parameter sweep.

The runner uses gene expression directly, constructs BANKSY representations for
a fixed k_geom/lambda grid, and sweeps Leiden resolution and seed. Expensive
preprocessing, augmented matrices, PCA embeddings, and feature-space graphs are
stored in signature-aware caches. The optional target-k search tries more Leiden
resolutions on the same graph and records every partition for later scoring.
"""

import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from decimal import Decimal
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.decomposition import PCA


METHOD_NAME = "banksy"
CACHE_SCHEMA_VERSION = 2
SUMMARY_COLUMNS = [
    "dataset_id",
    "preprocessing_id",
    "k_geom",
    "lambda",
    "max_m",
    "nbr_weight_decay",
    "variance_balance",
    "pca_dim",
    "pca_seed",
    "leiden_nn",
    "resolution",
    "seed",
    "observed_k",
    "modularity",
    "runtime_seconds",
    "labels_path",
    "status",
]


def load_yaml(path):
    with open(path, "r") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("YAML root must be a mapping: {}".format(path))
    return value


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def number_token(value):
    return format(float(value), ".12g")


def parse_number_list(value, name, cast=float):
    if not isinstance(value, list) or not value:
        raise ValueError("{} must be a non-empty YAML list".format(name))
    parsed = [cast(item) for item in value]
    if len(set(parsed)) != len(parsed):
        raise ValueError("{} contains duplicate values: {}".format(name, parsed))
    return parsed


def parse_resolutions(value):
    """Accept either an explicit list or {start, stop, step}.

    Examples:
      resolutions: [0.1, 1, 2]
      resolutions: {start: 0.1, stop: 2.0, step: 0.1}
    The range form includes stop when it falls exactly on the grid.
    """
    if isinstance(value, list):
        resolutions = parse_number_list(value, "clustering.resolutions", float)
    elif isinstance(value, dict):
        missing = [key for key in ("start", "stop", "step") if key not in value]
        if missing:
            raise ValueError(
                "clustering.resolutions range is missing: {}".format(", ".join(missing))
            )
        start = Decimal(str(value["start"]))
        stop = Decimal(str(value["stop"]))
        step = Decimal(str(value["step"]))
        if step <= 0:
            raise ValueError("clustering.resolutions.step must be positive")
        if stop < start:
            raise ValueError("clustering.resolutions.stop must be >= start")
        resolutions = []
        current = start
        while current <= stop:
            resolutions.append(float(current))
            current += step
    else:
        raise ValueError(
            "clustering.resolutions must be either a list such as [0.1, 1, 2] "
            "or a mapping with start/stop/step"
        )
    if any(value <= 0 for value in resolutions):
        raise ValueError("All Leiden resolutions must be > 0")
    return resolutions


def resolve_settings(method_config, target_range=None):
    preprocessing = dict(method_config.get("preprocessing", {}))
    hvg = dict(preprocessing.get("hvg", {}))
    banksy = dict(method_config.get("banksy", {}))
    embedding = dict(method_config.get("embedding", {}))
    clustering = dict(method_config.get("clustering", {}))
    runtime = dict(method_config.get("runtime", {}))

    required_banksy = ["k_geoms", "lambdas"]
    missing = [key for key in required_banksy if key not in banksy]
    if missing:
        raise ValueError("banksy section is missing: {}".format(", ".join(missing)))
    if "resolutions" not in clustering:
        raise ValueError("clustering.resolutions is required")

    settings = {
        "output_root": str(method_config.get("output_root", "./benchmark_outputs")),
        "preprocessing": {
            "matrix": str(preprocessing.get("matrix", "X")),
            "min_cells_per_gene": int(preprocessing.get("min_cells_per_gene", 1)),
            "normalize_total": bool(preprocessing.get("normalize_total", False)),
            "target_sum": float(preprocessing.get("target_sum", 10000.0)),
            "log1p": bool(preprocessing.get("log1p", False)),
            "hvg": {
                "enabled": bool(hvg.get("enabled", False)),
                "n_top_genes": int(hvg.get("n_top_genes", 2000)),
                "flavor": str(hvg.get("flavor", "seurat")),
            },
            "zscore": bool(preprocessing.get("zscore", True)),
            "zscore_clip": (
                None
                if preprocessing.get("zscore_clip", 10.0) is None
                else float(preprocessing.get("zscore_clip", 10.0))
            ),
        },
        "k_geoms": parse_number_list(banksy["k_geoms"], "banksy.k_geoms", int),
        "lambdas": parse_number_list(banksy["lambdas"], "banksy.lambdas", float),
        "max_ms": parse_number_list(
            banksy.get("max_m", [1])
            if isinstance(banksy.get("max_m", [1]), list)
            else [banksy.get("max_m", 1)],
            "banksy.max_m",
            int,
        ),
        "nbr_weight_decay": str(banksy.get("nbr_weight_decay", "scaled_gaussian")),
        "variance_balance": bool(banksy.get("variance_balance", False)),
        "pca_dim": int(embedding.get("pca_dim", 20)),
        "pca_seed": int(embedding.get("pca_seed", 0)),
        "pca_svd_solver": str(embedding.get("svd_solver", "auto")),
        "leiden_nn": int(clustering.get("leiden_nn", 50)),
        "resolutions": parse_resolutions(clustering["resolutions"]),
        "seeds": parse_number_list(clustering.get("seeds", [0]), "clustering.seeds", int),
        "num_iterations": int(clustering.get("num_iterations", -1)),
        "shared_nn_max_rank": int(clustering.get("shared_nn_max_rank", 3)),
        "shared_nn_min_shared_nbrs": int(clustering.get("shared_nn_min_shared_nbrs", 5)),
        "nn_algorithm": str(clustering.get("nn_algorithm", "ball_tree")),
        "resume": bool(runtime.get("resume", True)),
        "cache_intermediates": bool(runtime.get("cache_intermediates", True)),
        "continue_on_error": bool(runtime.get("continue_on_error", True)),
    }

    target_options = clustering.get("target_search")
    if target_range is not None:
        if target_options is None or target_options is False:
            target_options = {}
        if not isinstance(target_options, dict):
            raise ValueError("clustering.target_search must be a mapping")
        target_options = dict(target_options)
        target_options["targets"] = {"start": target_range[0], "stop": target_range[1]}
    if target_options is not None and target_options is not False:
        from banksy_target_search import parse_target_search

        search = parse_target_search(target_options, settings["resolutions"])
        if search is not None:
            settings["target_search"] = search

    if any(value <= 0 for value in settings["k_geoms"]):
        raise ValueError("All banksy.k_geoms values must be positive")
    if any(value < 0 or value > 1 for value in settings["lambdas"]):
        raise ValueError("All banksy.lambdas values must lie in [0, 1]")
    if any(value not in (0, 1) for value in settings["max_ms"]):
        raise ValueError("Every banksy.max_m value must currently be 0 or 1")
    if settings["pca_dim"] < 2:
        raise ValueError("embedding.pca_dim must be at least 2")
    if settings["leiden_nn"] < 2:
        raise ValueError("clustering.leiden_nn must be at least 2")
    prep = settings["preprocessing"]
    if prep["min_cells_per_gene"] < 1:
        raise ValueError("preprocessing.min_cells_per_gene must be >= 1")
    if prep["normalize_total"] and prep["target_sum"] <= 0:
        raise ValueError("preprocessing.target_sum must be positive")
    if prep["hvg"]["enabled"] and prep["hvg"]["n_top_genes"] < 2:
        raise ValueError("preprocessing.hvg.n_top_genes must be >= 2")
    return settings


def package_version(distribution_names):
    try:
        try:
            from importlib import metadata
        except ImportError:
            import importlib_metadata as metadata
        for name in distribution_names:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
    except Exception:
        pass
    return "unknown"


def environment_metadata():
    return {
        "created_at": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            "anndata": package_version(["anndata"]),
            "numpy": package_version(["numpy"]),
            "pandas": package_version(["pandas"]),
            "pybanksy": package_version(["pybanksy", "banksy-py"]),
            "scikit-learn": package_version(["scikit-learn"]),
            "scipy": package_version(["scipy"]),
            "leidenalg": package_version(["leidenalg"]),
            "igraph": package_version(["igraph", "python-igraph"]),
        },
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def atomic_yaml(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as handle:
        yaml.safe_dump(value, handle, sort_keys=False)
    os.replace(str(temporary), str(path))


def atomic_dataframe(path, dataframe, index=False, compression=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    dataframe.to_csv(temporary, index=index, compression=compression)
    os.replace(str(temporary), str(path))


def atomic_done(path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as handle:
        handle.write("done\n")
    os.replace(str(temporary), str(path))


def atomic_numpy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(str(temporary), str(path))


def atomic_sparse_npz(path, matrix):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    sparse.save_npz(str(temporary), matrix, compressed=True)
    os.replace(str(temporary), str(path))


def atomic_text_lines(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w") as handle:
        for value in values:
            handle.write(str(value).replace("\n", " ") + "\n")
    os.replace(str(temporary), str(path))


def save_matrix_payload(directory, matrix):
    directory = Path(directory)
    if sparse.issparse(matrix):
        atomic_sparse_npz(directory / "matrix.npz", matrix.tocsr())
        try:
            (directory / "matrix.npy").unlink()
        except FileNotFoundError:
            pass
        return "matrix.npz", "sparse_csr"
    atomic_numpy(directory / "matrix.npy", np.asarray(matrix))
    try:
        (directory / "matrix.npz").unlink()
    except FileNotFoundError:
        pass
    return "matrix.npy", "dense"


def load_matrix_payload(directory, metadata):
    directory = Path(directory)
    filename = metadata.get("matrix_file")
    if filename == "matrix.npz":
        return sparse.load_npz(str(directory / filename)).tocsr()
    if filename == "matrix.npy":
        return np.load(directory / filename, allow_pickle=False)
    raise ValueError("Unrecognized cached matrix payload")


def save_preprocessing_cache(directory, adata, signature, runtime_seconds):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    remove_done_marker(directory)
    matrix_file, storage = save_matrix_payload(directory, adata.X)
    atomic_numpy(directory / "coords.npy", np.asarray(adata.obsm["spatial"]))
    atomic_text_lines(directory / "obs_names.txt", adata.obs_names.astype(str))
    atomic_text_lines(directory / "var_names.txt", adata.var_names.astype(str))
    metadata = {
        "status": "completed",
        "created_at": datetime.now().astimezone().isoformat(),
        "signature": signature,
        "shape": [int(adata.n_obs), int(adata.n_vars)],
        "matrix_file": matrix_file,
        "storage": storage,
        "obs_names_sha256": obs_names_digest(adata.obs_names),
        "runtime_seconds": float(runtime_seconds),
    }
    atomic_json(directory / "metadata.json", metadata)
    atomic_done(directory / "DONE")


def load_preprocessing_cache(directory, expected_signature):
    directory = Path(directory)
    if not (directory / "DONE").is_file():
        return None
    try:
        import anndata as ad

        with open(directory / "metadata.json", "r") as handle:
            metadata = json.load(handle)
        if metadata.get("status") != "completed":
            return None
        if metadata.get("signature") != expected_signature:
            return None
        matrix = load_matrix_payload(directory, metadata)
        coords = np.load(directory / "coords.npy", allow_pickle=False)
        with open(directory / "obs_names.txt", "r") as handle:
            obs_names = pd.Index([line.rstrip("\n") for line in handle])
        with open(directory / "var_names.txt", "r") as handle:
            var_names = pd.Index([line.rstrip("\n") for line in handle])
        validate_expression_inputs(matrix, obs_names, var_names, coords)
        if list(matrix.shape) != metadata.get("shape"):
            return None
        if obs_names_digest(obs_names) != metadata.get("obs_names_sha256"):
            return None
        obs = pd.DataFrame(index=obs_names)
        obs["x"] = coords[:, 0]
        obs["y"] = coords[:, 1]
        result = ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=var_names))
        result.obsm["spatial"] = coords
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_banksy_matrix_cache(directory, matrix, signature, obs_digest, runtime_seconds):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    remove_done_marker(directory)
    matrix_file, storage = save_matrix_payload(directory, matrix)
    metadata = {
        "status": "completed",
        "created_at": datetime.now().astimezone().isoformat(),
        "signature": signature,
        "shape": list(matrix.shape),
        "matrix_file": matrix_file,
        "storage": storage,
        "obs_names_sha256": obs_digest,
        "runtime_seconds": float(runtime_seconds),
    }
    atomic_json(directory / "metadata.json", metadata)
    atomic_done(directory / "DONE")


def load_banksy_matrix_cache(directory, expected_signature, n_cells, obs_digest):
    directory = Path(directory)
    if not (directory / "DONE").is_file():
        return None
    try:
        with open(directory / "metadata.json", "r") as handle:
            metadata = json.load(handle)
        if metadata.get("status") != "completed":
            return None
        if metadata.get("signature") != expected_signature:
            return None
        if metadata.get("obs_names_sha256") != obs_digest:
            return None
        matrix = load_matrix_payload(directory, metadata)
        if matrix.ndim != 2 or matrix.shape[0] != n_cells:
            return None
        if list(matrix.shape) != metadata.get("shape"):
            return None
        values = matrix.data if sparse.issparse(matrix) else matrix
        if values.size and not np.isfinite(values).all():
            return None
        return matrix
    except (OSError, ValueError, KeyError, TypeError):
        return None


def remove_done_marker(directory):
    try:
        (Path(directory) / "DONE").unlink()
    except FileNotFoundError:
        pass


def merge_preprocessing(settings, dataset):
    """Merge dataset-specific preprocessing over method defaults."""
    merged = dict(settings["preprocessing"])
    merged["hvg"] = dict(settings["preprocessing"]["hvg"])
    override = dict(dataset.get("preprocessing", {}))
    override_hvg = dict(override.pop("hvg", {}))
    merged.update(override)
    merged["hvg"].update(override_hvg)
    return merged


def preprocessing_signature(dataset, preprocessing, resolved_input_signature, software):
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_kind": "preprocessed_expression",
        "dataset_id": dataset["id"],
        "input": resolved_input_signature,
        "spatial_key": str(dataset["spatial_key"]),
        "preprocessing": preprocessing,
        "software": {
            "anndata": software.get("anndata"),
            "numpy": software.get("numpy"),
            "scipy": software.get("scipy"),
            "scanpy": software.get("scanpy"),
        },
    }


def digest_signature(signature, length=12):
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def validate_expression_inputs(matrix, obs_names, var_names, coords):
    if matrix.ndim != 2:
        raise ValueError("Expression matrix must be two-dimensional")
    if matrix.shape != (len(obs_names), len(var_names)):
        raise ValueError("Expression matrix and name dimensions do not agree")
    if matrix.shape[0] < 3 or matrix.shape[1] < 2:
        raise ValueError("BANKSY requires at least 3 cells and 2 genes")
    if not obs_names.is_unique:
        raise ValueError("Input adata.obs_names must be unique")
    if not var_names.is_unique:
        raise ValueError("Input adata.var_names must be unique")
    if coords.ndim != 2 or coords.shape != (len(obs_names), 2):
        raise ValueError("Spatial coordinates must have shape (n_cells, 2)")
    if not np.isfinite(coords).all():
        raise ValueError("Spatial coordinates contain NaN or infinite values")
    values = matrix.data if sparse.issparse(matrix) else matrix
    if values.size and not np.isfinite(values).all():
        raise ValueError("Expression matrix contains NaN or infinite values")


def gene_nonzero_counts(matrix):
    if sparse.issparse(matrix):
        return np.asarray(matrix.getnnz(axis=0)).ravel()
    return np.count_nonzero(matrix, axis=0)


def normalize_total(matrix, target_sum):
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Cannot normalize cells with non-positive total expression")
    scale = np.asarray(target_sum / totals, dtype=np.float32)
    if sparse.issparse(matrix):
        return sparse.diags(scale).dot(matrix).tocsr()
    return matrix * scale[:, None]


def log1p_matrix(matrix):
    if sparse.issparse(matrix):
        result = matrix.copy().tocsr()
        result.data = np.log1p(result.data)
        return result
    return np.log1p(matrix)


def zscore_matrix(matrix, clip_value):
    # BANKSY's documented preprocessing z-scores each gene. A dense float32
    # representation is intentional here; it also prevents repeated densification
    # inside each lambda-specific PCA call.
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    dense = np.asarray(dense, dtype=np.float32)
    means = dense.mean(axis=0, dtype=np.float64)
    std = dense.std(axis=0, dtype=np.float64)
    keep = std > 0
    if not np.all(keep):
        dense = dense[:, keep]
        means = means[keep]
        std = std[keep]
    dense = (dense - means.astype(np.float32)) / std.astype(np.float32)
    if clip_value is not None:
        np.clip(dense, -float(clip_value), float(clip_value), out=dense)
    return dense, keep


def preprocess_expression(dataset, preprocessing):
    import anndata as ad

    for key in ("adata", "spatial_key"):
        if key not in dataset:
            raise ValueError("Dataset {!r} is missing {!r}".format(dataset["id"], key))
    source_path = Path(dataset["adata"]).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError("Input H5AD not found: {}".format(source_path))
    source = ad.read_h5ad(str(source_path))
    spatial_key = dataset["spatial_key"]
    if spatial_key not in source.obsm:
        raise KeyError(
            "obsm key {!r} not found; available keys are {}".format(
                spatial_key, list(source.obsm.keys())
            )
        )
    matrix_key = preprocessing["matrix"]
    if matrix_key == "X":
        matrix = source.X
        var_names = pd.Index(source.var_names.astype(str))
    elif matrix_key == "raw":
        if source.raw is None:
            raise KeyError("preprocessing.matrix is raw but adata.raw is absent")
        matrix = source.raw.X
        var_names = pd.Index(source.raw.var_names.astype(str))
    else:
        if matrix_key not in source.layers:
            raise KeyError(
                "Layer {!r} not found; available layers are {}".format(
                    matrix_key, list(source.layers.keys())
                )
            )
        matrix = source.layers[matrix_key]
        var_names = pd.Index(source.var_names.astype(str))
    matrix = matrix.copy()
    if sparse.issparse(matrix):
        matrix = matrix.tocsr().astype(np.float32)
        matrix.eliminate_zeros()
    else:
        matrix = np.asarray(matrix, dtype=np.float32)
    obs_names = pd.Index(source.obs_names.astype(str))
    coords = np.asarray(source.obsm[spatial_key])[:, :2].astype(np.float64, copy=True)
    validate_expression_inputs(matrix, obs_names, var_names, coords)

    keep = gene_nonzero_counts(matrix) >= int(preprocessing["min_cells_per_gene"])
    if not np.any(keep):
        raise ValueError("Gene filtering removed every feature")
    matrix = matrix[:, keep]
    var_names = var_names[keep]
    if preprocessing["normalize_total"]:
        matrix = normalize_total(matrix, preprocessing["target_sum"])
    if preprocessing["log1p"]:
        values = matrix.data if sparse.issparse(matrix) else matrix
        if values.size and np.min(values) < 0:
            raise ValueError("log1p requested but expression contains negative values")
        matrix = log1p_matrix(matrix)

    hvg = preprocessing["hvg"]
    if hvg["enabled"] and matrix.shape[1] > int(hvg["n_top_genes"]):
        import scanpy as sc

        temporary = ad.AnnData(X=matrix, var=pd.DataFrame(index=var_names))
        sc.pp.highly_variable_genes(
            temporary,
            n_top_genes=int(hvg["n_top_genes"]),
            flavor=hvg["flavor"],
            subset=True,
        )
        matrix = temporary.X
        var_names = pd.Index(temporary.var_names.astype(str))

    if preprocessing["zscore"]:
        matrix, nonconstant = zscore_matrix(matrix, preprocessing["zscore_clip"])
        var_names = var_names[nonconstant]
    validate_expression_inputs(matrix, obs_names, var_names, coords)
    obs = pd.DataFrame(index=obs_names)
    obs["x"] = coords[:, 0]
    obs["y"] = coords[:, 1]
    result = ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=var_names))
    result.obsm["spatial"] = coords
    return result


def result_dir(
    dataset_outdir,
    preprocessing_id,
    settings,
    k_geom,
    lambda_value,
    resolution,
    seed,
):
    model_id = digest_signature(
        {
            "preprocessing_id": preprocessing_id,
            "k_geom": int(k_geom),
            "lambda": float(lambda_value),
            "max_m": int(settings["max_m"]),
            "nbr_weight_decay": settings["nbr_weight_decay"],
            "variance_balance": bool(settings["variance_balance"]),
            "pca_dim": int(settings["pca_dim"]),
            "pca_seed": int(settings["pca_seed"]),
            "pca_svd_solver": settings["pca_svd_solver"],
            "leiden_nn": int(settings["leiden_nn"]),
            "num_iterations": int(settings["num_iterations"]),
            "shared_nn_max_rank": int(settings["shared_nn_max_rank"]),
            "shared_nn_min_shared_nbrs": int(settings["shared_nn_min_shared_nbrs"]),
            "nn_algorithm": settings["nn_algorithm"],
        }
    )
    return (
        Path(dataset_outdir)
        / "runs"
        / "preproc_{}".format(preprocessing_id)
        / "max_m_{}".format(settings["max_m"])
        / "k_geom_{}".format(k_geom)
        / "lambda_{}".format(number_token(lambda_value))
        / "pca_{}".format(settings["pca_dim"])
        / "leiden_nn_{}".format(settings["leiden_nn"])
        / "model_{}".format(model_id)
        / "resolution_{}".format(number_token(resolution))
        / "seed_{}".format(seed)
    )


def result_complete(directory):
    directory = Path(directory)
    return (
        (directory / "DONE").is_file()
        and (directory / "labels.csv.gz").is_file()
        and (directory / "metadata.json").is_file()
    )


def requested_tasks(settings):
    for k_geom in settings["k_geoms"]:
        for lambda_value in settings["lambdas"]:
            for resolution in settings["resolutions"]:
                for seed in settings["seeds"]:
                    yield k_geom, lambda_value, resolution, seed


def input_signature(dataset):
    adata_path = Path(dataset["adata"]).expanduser().resolve()
    stat = adata_path.stat()
    return {
        "path": str(adata_path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "spatial_key": str(dataset["spatial_key"]),
    }


def cache_software_signature():
    return {
        "numpy": package_version(["numpy"]),
        "scipy": package_version(["scipy"]),
        "scikit_learn": package_version(["scikit-learn"]),
        "pybanksy": package_version(["pybanksy", "banksy-py"]),
        "igraph": package_version(["igraph", "python-igraph"]),
        "leidenalg": package_version(["leidenalg"]),
        "anndata": package_version(["anndata"]),
        "scanpy": package_version(["scanpy"]),
    }


def obs_names_digest(obs_names):
    digest = hashlib.sha256()
    for value in obs_names.astype(str):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def pca_cache_signature(
    dataset,
    settings,
    k_geom,
    lambda_value,
    resolved_input_signature,
    resolved_preprocessing_signature,
    banksy_matrix_signature,
    software_signature,
):
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_kind": "pca_embedding",
        "dataset_id": dataset["id"],
        "input": resolved_input_signature,
        "preprocessing_signature": resolved_preprocessing_signature,
        "banksy_matrix_signature": banksy_matrix_signature,
        "k_geom": int(k_geom),
        "lambda": float(lambda_value),
        "max_m": int(settings["max_m"]),
        "nbr_weight_decay": settings["nbr_weight_decay"],
        "variance_balance": bool(settings["variance_balance"]),
        "pca_dim_requested": int(settings["pca_dim"]),
        "pca_seed": int(settings["pca_seed"]),
        "pca_svd_solver": settings["pca_svd_solver"],
        "software": software_signature,
    }


def graph_cache_signature(pca_signature, settings):
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_kind": "feature_space_graph",
        "pca_signature": pca_signature,
        "leiden_nn": int(settings["leiden_nn"]),
        "nns_have_weights": True,
        "compute_shared_nn": True,
        "filter_shared_nn": True,
        "shared_nn_max_rank": int(settings["shared_nn_max_rank"]),
        "shared_nn_min_shared_nbrs": int(settings["shared_nn_min_shared_nbrs"]),
        "nn_algorithm": settings["nn_algorithm"],
    }


def banksy_matrix_cache_signature(
    dataset,
    settings,
    k_geom,
    lambda_value,
    resolved_preprocessing_signature,
    software_signature,
):
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "cache_kind": "banksy_augmented_matrix",
        "dataset_id": dataset["id"],
        "preprocessing_signature": resolved_preprocessing_signature,
        "k_geom": int(k_geom),
        "lambda": float(lambda_value),
        "max_m": int(settings["max_m"]),
        "nbr_weight_decay": settings["nbr_weight_decay"],
        "variance_balance": bool(settings["variance_balance"]),
        "software": {"pybanksy": software_signature.get("pybanksy")},
    }


def intermediate_cache_dirs(
    dataset_outdir,
    preprocessing_id,
    settings,
    k_geom,
    lambda_value,
    pca_signature,
    graph_signature,
):
    root = (
        Path(dataset_outdir)
        / "cache"
        / "preproc_{}".format(preprocessing_id)
        / "max_m_{}".format(settings["max_m"])
        / "k_geom_{}".format(k_geom)
        / "lambda_{}".format(number_token(lambda_value))
    )
    return (
        root
        / "banksy_matrix_{}".format(
            digest_signature(pca_signature["banksy_matrix_signature"])
        ),
        root / "pca_{}".format(digest_signature(pca_signature)),
        root / "feature_graph_{}".format(digest_signature(graph_signature)),
    )


def cache_metadata_matches(directory, data_filename, expected_signature):
    directory = Path(directory)
    if not (directory / "DONE").is_file():
        return False, None
    if not (directory / data_filename).is_file():
        return False, None
    try:
        with open(directory / "metadata.json", "r") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return False, None
    if metadata.get("status") != "completed":
        return False, metadata
    if metadata.get("signature") != expected_signature:
        return False, metadata
    return True, metadata


def load_pca_cache(directory, expected_signature, n_cells, expected_obs_digest):
    matches, metadata = cache_metadata_matches(directory, "embedding.npy", expected_signature)
    if not matches:
        return None
    try:
        embedding = np.load(Path(directory) / "embedding.npy", allow_pickle=False)
    except (OSError, ValueError):
        return None
    if embedding.ndim != 2 or embedding.shape[0] != n_cells:
        return None
    if list(embedding.shape) != metadata.get("shape"):
        return None
    if metadata.get("obs_names_sha256") != expected_obs_digest:
        return None
    if not np.isfinite(embedding).all():
        return None
    return embedding


def save_pca_cache(
    directory,
    embedding,
    signature,
    expected_obs_digest,
    runtime_seconds,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    remove_done_marker(directory)
    atomic_numpy(directory / "embedding.npy", embedding)
    metadata = {
        "status": "completed",
        "created_at": datetime.now().astimezone().isoformat(),
        "signature": signature,
        "shape": list(embedding.shape),
        "dtype": str(embedding.dtype),
        "obs_names_sha256": expected_obs_digest,
        "runtime_seconds": float(runtime_seconds),
    }
    atomic_json(directory / "metadata.json", metadata)
    atomic_done(directory / "DONE")


def load_graph_cache(directory, expected_signature, n_cells, expected_obs_digest):
    matches, metadata = cache_metadata_matches(directory, "graph.npz", expected_signature)
    if not matches:
        return None
    try:
        graph = sparse.load_npz(str(Path(directory) / "graph.npz")).tocsr()
    except (OSError, ValueError):
        return None
    if graph.shape != (n_cells, n_cells):
        return None
    if list(graph.shape) != metadata.get("shape"):
        return None
    if int(graph.nnz) != metadata.get("nnz"):
        return None
    if not isinstance(metadata.get("pca_dim"), int) or metadata["pca_dim"] < 2:
        return None
    if metadata.get("obs_names_sha256") != expected_obs_digest:
        return None
    if graph.data.size and not np.isfinite(graph.data).all():
        return None
    return graph


def save_graph_cache(
    directory,
    graph,
    signature,
    expected_obs_digest,
    pca_dim,
    runtime_seconds,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    remove_done_marker(directory)
    graph = graph.tocsr()
    atomic_sparse_npz(directory / "graph.npz", graph)
    metadata = {
        "status": "completed",
        "created_at": datetime.now().astimezone().isoformat(),
        "signature": signature,
        "shape": list(graph.shape),
        "nnz": int(graph.nnz),
        "dtype": str(graph.dtype),
        "pca_dim": int(pca_dim),
        "obs_names_sha256": expected_obs_digest,
        "runtime_seconds": float(runtime_seconds),
    }
    atomic_json(directory / "metadata.json", metadata)
    atomic_done(directory / "DONE")


def csr_to_igraph(graph_matrix):
    import igraph

    sources, targets = graph_matrix.nonzero()
    if len(sources) != len(graph_matrix.data):
        raise ValueError(
            "Cached graph contains explicit zero entries; cannot reproduce "
            "BANKSY's CSR-to-igraph conversion exactly"
        )
    return igraph.Graph(
        zip(sources.tolist(), targets.tolist()),
        edge_attrs={"weight": graph_matrix.data.tolist()},
    )


def partition_weighted_graph(graph, resolution, num_iterations, seed):
    import leidenalg

    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=float(resolution),
        weights="weight",
        n_iterations=int(num_iterations),
        seed=int(seed),
    )
    return np.asarray(partition.membership), float(partition.modularity)


def request_signature(
    dataset,
    settings,
    k_geom,
    lambda_value,
    resolution,
    seed,
    resolved_input_signature=None,
    resolved_preprocessing_signature=None,
):
    return {
        "dataset_id": dataset["id"],
        "input": resolved_input_signature or input_signature(dataset),
        "preprocessing_signature": resolved_preprocessing_signature,
        "k_geom": int(k_geom),
        "lambda": float(lambda_value),
        "max_m": int(settings["max_m"]),
        "nbr_weight_decay": settings["nbr_weight_decay"],
        "variance_balance": bool(settings["variance_balance"]),
        "pca_dim_requested": int(settings["pca_dim"]),
        "pca_seed": int(settings["pca_seed"]),
        "pca_svd_solver": settings["pca_svd_solver"],
        "leiden_nn": int(settings["leiden_nn"]),
        "resolution": float(resolution),
        "seed": int(seed),
        "num_iterations": int(settings["num_iterations"]),
        "shared_nn_max_rank": int(settings["shared_nn_max_rank"]),
        "shared_nn_min_shared_nbrs": int(settings["shared_nn_min_shared_nbrs"]),
        "nn_algorithm": settings["nn_algorithm"],
    }


def completed_metadata(directory, expected_signature):
    if result_complete(directory):
        try:
            with open(Path(directory) / "metadata.json", "r") as handle:
                metadata = json.load(handle)
            if metadata.get("request_signature") == expected_signature:
                return metadata
        except (OSError, ValueError, AttributeError):
            pass
    return None


def result_matches_request(directory, expected_signature):
    return completed_metadata(directory, expected_signature) is not None


def task_should_run(directory, resume, force, expected_signature=None):
    if force:
        return True
    if resume:
        if expected_signature is None:
            return not result_complete(directory)
        return not result_matches_request(directory, expected_signature)
    return True


def signature_key(signature):
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def collect_summary(dataset_outdir, allowed_signature_keys=None):
    dataset_outdir = Path(dataset_outdir)
    rows = []
    for metadata_path in (dataset_outdir / "runs").rglob("metadata.json"):
        directory = metadata_path.parent
        if not result_complete(directory):
            continue
        try:
            with open(metadata_path, "r") as handle:
                row = json.load(handle)
            if row.get("status") == "completed":
                if allowed_signature_keys is not None:
                    row_signature = row.get("request_signature")
                    if (
                        row_signature is None
                        or signature_key(row_signature) not in allowed_signature_keys
                    ):
                        continue
                rows.append(row)
        except (OSError, ValueError):
            continue
    summary = pd.DataFrame(rows)
    if summary.empty:
        summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
    else:
        for column in SUMMARY_COLUMNS:
            if column not in summary.columns:
                summary[column] = np.nan
        summary = summary[SUMMARY_COLUMNS].sort_values(
            ["preprocessing_id", "max_m", "k_geom", "lambda", "resolution", "seed"],
            kind="mergesort",
        )
    return summary


def rebuild_summary(dataset_outdir, allowed_signature_keys=None):
    summary = collect_summary(dataset_outdir, allowed_signature_keys)
    atomic_dataframe(dataset_outdir / "summary.csv", summary, index=False)
    history = collect_summary(dataset_outdir, allowed_signature_keys=None)
    atomic_dataframe(dataset_outdir / "summary_history.csv", history, index=False)
    return summary


def find_decay_entries(banksy_dict, expected_decay):
    if expected_decay in banksy_dict:
        return expected_decay, banksy_dict[expected_decay]
    normalized = expected_decay.replace("_", " ").lower()
    for key, entries in banksy_dict.items():
        if str(key).replace("_", " ").lower() == normalized:
            return key, entries
    candidate_keys = [key for key, value in banksy_dict.items() if isinstance(value, dict)]
    if len(candidate_keys) == 1:
        key = candidate_keys[0]
        return key, banksy_dict[key]
    raise KeyError(
        "Could not find BANKSY decay {!r}; available keys: {}".format(
            expected_decay, list(banksy_dict.keys())
        )
    )


def find_lambda_adata(entries, lambda_value):
    for key, entry in entries.items():
        if isinstance(key, (int, float, np.integer, np.floating)):
            if np.isclose(float(key), float(lambda_value), rtol=0, atol=1e-12):
                return entry["adata"]
    raise KeyError(
        "BANKSY representation for lambda={} was not found; available keys: {}".format(
            lambda_value, list(entries.keys())
        )
    )


def graph_leaves(
    dataset,
    settings,
    k_geom,
    lambda_value,
    dataset_outdir,
    preprocessing_id,
    input_sig,
    prep_sig,
    resume,
    force,
    allowed_keys,
    extra_keys,
    search_reports,
):
    """Yield pending leaves, replaying the same search from completed partitions."""
    search = settings.get("target_search")
    initial = settings["resolutions"]
    remaining = deque(initial)
    observed = {}
    while remaining:
        resolution = remaining.popleft()
        counts = []
        for seed in settings["seeds"]:
            directory = result_dir(
                dataset_outdir,
                preprocessing_id,
                settings,
                k_geom,
                lambda_value,
                resolution,
                seed,
            )
            signature = request_signature(
                dataset, settings, k_geom, lambda_value, resolution, seed, input_sig, prep_sig
            )
            if resolution not in initial:
                key = signature_key(signature)
                allowed_keys.add(key)
                extra_keys.add(key)
            metadata = (
                completed_metadata(directory, signature) if resume and not force else None
            )
            if metadata is None or (
                search
                and (
                    metadata.get("status") != "completed"
                    or type(metadata.get("observed_k")) is not int
                    or metadata["observed_k"] < 1
                )
            ):
                yield resolution, seed, directory, signature
                if search:
                    # The caller commits the metadata and DONE before resuming this iterator.
                    with open(directory / "metadata.json", "r") as handle:
                        metadata = json.load(handle)
            if search:
                counts.append(metadata["observed_k"])

        if not search:
            continue
        observed[resolution] = counts
        if not remaining and len(observed) - len(initial) < search["max_extra"]:
            from banksy_target_search import next_resolution

            candidate = next_resolution(observed, search)
            if candidate is not None:
                if candidate in observed:
                    raise RuntimeError("Target search proposed an already tested resolution")
                remaining.append(candidate)

    if search:
        realized = sorted({k for counts in observed.values() for k in counts})
        targets = set(search["targets"])
        missing = sorted(targets.difference(realized))
        if not missing:
            stop_reason = "targets_met"
        elif len(observed) - len(initial) >= search["max_extra"]:
            stop_reason = "max_extra"
        else:
            stop_reason = "no_candidate"
        print(
            "[{}] max_m={} k_geom={} lambda={} | covered k={} | missing k={} | "
            "tested {} resolutions | stop={}".format(
                dataset["id"],
                settings["max_m"],
                k_geom,
                number_token(lambda_value),
                sorted(targets.intersection(realized)),
                missing,
                len(observed),
                stop_reason,
            ),
            flush=True,
        )
        search_reports.append(
            {
                "max_m": settings["max_m"],
                "k_geom": k_geom,
                "lambda": lambda_value,
                "requested_k": sorted(targets),
                "tested_resolutions": list(observed),
                "observed_counts": [
                    {
                        "resolution": res,
                        "observed_k_by_seed": dict(zip(settings["seeds"], counts)),
                    }
                    for res, counts in observed.items()
                ],
                "realized_k": realized,
                "missing_k": missing,
                "stop_reason": stop_reason,
            }
        )


def run_dataset_single_max_m(
    dataset,
    settings,
    resume,
    force,
    rebuild_cache=False,
    extra_keys=None,
    search_reports=None,
):
    if extra_keys is None:
        extra_keys = set()
    if search_reports is None:
        search_reports = []
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    from banksy.main import LeidenPartition

    dataset_id = dataset["id"]
    dataset_outdir = (
        Path(settings["output_root"]).expanduser().resolve() / METHOD_NAME / dataset_id
    )
    dataset_outdir.mkdir(parents=True, exist_ok=True)
    dataset_started = time.time()
    resolved_input_signature = input_signature(dataset)
    software_signature = cache_software_signature()
    preprocessing = merge_preprocessing(settings, dataset)
    resolved_preprocessing_signature = preprocessing_signature(
        dataset, preprocessing, resolved_input_signature, software_signature
    )
    preprocessing_id = digest_signature(resolved_preprocessing_signature)
    allowed_signature_keys = set()
    for k_geom, lambda_value, resolution, seed in requested_tasks(settings):
        allowed_signature_keys.add(
            signature_key(
                request_signature(
                    dataset,
                    settings,
                    k_geom,
                    lambda_value,
                    resolution,
                    seed,
                    resolved_input_signature=resolved_input_signature,
                    resolved_preprocessing_signature=resolved_preprocessing_signature,
                )
            )
        )
    run_status = {
        "dataset_id": dataset_id,
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "resume": resume,
        "force": force,
        "rebuild_cache": rebuild_cache,
        "preprocessing_id": preprocessing_id,
    }
    atomic_json(dataset_outdir / "run_status.json", run_status)
    rebuild_summary(dataset_outdir, allowed_signature_keys=allowed_signature_keys)

    resolved = {
        "dataset": dataset,
        "method": METHOD_NAME,
        "settings": settings,
        "resume": resume,
        "force": force,
        "rebuild_cache": rebuild_cache,
        "preprocessing_id": preprocessing_id,
        "preprocessing_signature": resolved_preprocessing_signature,
    }
    atomic_yaml(dataset_outdir / "resolved_config.yaml", resolved)
    atomic_json(dataset_outdir / "environment.json", environment_metadata())

    missing_by_k_geom = {}
    for k_geom in settings["k_geoms"]:
        for lambda_value in settings["lambdas"]:
            leaves = graph_leaves(
                dataset,
                settings,
                k_geom,
                lambda_value,
                dataset_outdir,
                preprocessing_id,
                resolved_input_signature,
                resolved_preprocessing_signature,
                resume,
                force,
                allowed_signature_keys,
                extra_keys,
                search_reports,
            )
            first = next(leaves, None)
            if first is not None:
                missing_by_k_geom.setdefault(k_geom, {})[lambda_value] = chain(
                    [first], leaves
                )

    if not missing_by_k_geom:
        print("[{}] all requested runs are complete; nothing to do".format(dataset_id))
        run_status.update(
            {
                "status": "completed",
                "finished_at": datetime.now().astimezone().isoformat(),
                "runtime_seconds": float(time.time() - dataset_started),
                "message": "All requested leaves were already complete.",
            }
        )
        if settings.get("target_search"):
            rebuild_summary(dataset_outdir, allowed_signature_keys=allowed_signature_keys)
            run_status["target_search"] = search_reports
        atomic_json(dataset_outdir / "run_status.json", run_status)
        return

    preprocessing_cache_dir = (
        dataset_outdir / "cache" / "preproc_{}".format(preprocessing_id) / "expression"
    )
    expression = None
    if settings["cache_intermediates"] and not rebuild_cache:
        expression = load_preprocessing_cache(
            preprocessing_cache_dir, resolved_preprocessing_signature
        )
    if expression is None:
        print(
            "[{}] preprocessing gene expression".format(dataset_id),
            flush=True,
        )
        preprocessing_started = time.time()
        expression = preprocess_expression(dataset, preprocessing)
        if settings["cache_intermediates"]:
            save_preprocessing_cache(
                preprocessing_cache_dir,
                expression,
                resolved_preprocessing_signature,
                time.time() - preprocessing_started,
            )
            print("[{}] saved preprocessing cache".format(dataset_id), flush=True)
    else:
        print("[{}] loaded preprocessing cache".format(dataset_id), flush=True)
    print(
        "[{}] BANKSY input: {:,} cells x {:,} genes (preproc {})".format(
            dataset_id, expression.n_obs, expression.n_vars, preprocessing_id
        ),
        flush=True,
    )
    if settings["leiden_nn"] >= expression.n_obs:
        raise ValueError(
            "leiden_nn={} must be smaller than n_cells={}".format(
                settings["leiden_nn"], expression.n_obs
            )
        )
    expected_obs_digest = obs_names_digest(expression.obs_names)

    for k_geom in settings["k_geoms"]:
        pending_by_lambda = missing_by_k_geom.get(k_geom, {})
        if not pending_by_lambda:
            print(
                "[{}] k_geom={}: all requested runs complete; skipping representation".format(
                    dataset_id, k_geom
                ),
                flush=True,
            )
            continue
        if k_geom >= expression.n_obs:
            raise ValueError(
                "k_geom={} must be smaller than n_cells={}".format(k_geom, expression.n_obs)
            )

        pca_signatures = {}
        matrix_signatures = {}
        graph_signatures = {}
        cache_dirs = {}
        graph_by_lambda = {}
        pca_dim_by_lambda = {}
        missing_graph_lambdas = []

        for lambda_value in pending_by_lambda:
            matrix_signature = banksy_matrix_cache_signature(
                dataset,
                settings,
                k_geom,
                lambda_value,
                resolved_preprocessing_signature,
                software_signature,
            )
            pca_signature = pca_cache_signature(
                dataset,
                settings,
                k_geom,
                lambda_value,
                resolved_input_signature,
                resolved_preprocessing_signature,
                matrix_signature,
                software_signature,
            )
            graph_signature = graph_cache_signature(pca_signature, settings)
            matrix_signatures[lambda_value] = matrix_signature
            pca_signatures[lambda_value] = pca_signature
            graph_signatures[lambda_value] = graph_signature
            cache_dirs[lambda_value] = intermediate_cache_dirs(
                dataset_outdir,
                preprocessing_id,
                settings,
                k_geom,
                lambda_value,
                pca_signature,
                graph_signature,
            )
            _, _, graph_cache_dir = cache_dirs[lambda_value]
            graph_matrix = None
            if settings["cache_intermediates"] and not rebuild_cache:
                graph_matrix = load_graph_cache(
                    graph_cache_dir,
                    graph_signature,
                    expression.n_obs,
                    expected_obs_digest,
                )
            if graph_matrix is None:
                missing_graph_lambdas.append(lambda_value)
            else:
                graph_by_lambda[lambda_value] = graph_matrix
                try:
                    with open(graph_cache_dir / "metadata.json", "r") as handle:
                        graph_metadata = json.load(handle)
                    pca_dim_by_lambda[lambda_value] = int(graph_metadata["pca_dim"])
                except (OSError, ValueError, KeyError, TypeError):
                    pca_dim_by_lambda[lambda_value] = int(settings["pca_dim"])
                print(
                    "[{}] k_geom={}, lambda={}: loaded feature-graph cache".format(
                        dataset_id, k_geom, number_token(lambda_value)
                    ),
                    flush=True,
                )

        pca_by_lambda = {}
        missing_pca_lambdas = []
        for lambda_value in missing_graph_lambdas:
            _, pca_cache_dir, _ = cache_dirs[lambda_value]
            reduced = None
            if settings["cache_intermediates"] and not rebuild_cache:
                reduced = load_pca_cache(
                    pca_cache_dir,
                    pca_signatures[lambda_value],
                    expression.n_obs,
                    expected_obs_digest,
                )
            if reduced is None:
                missing_pca_lambdas.append(lambda_value)
            else:
                pca_by_lambda[lambda_value] = reduced
                pca_dim_by_lambda[lambda_value] = int(reduced.shape[1])
                print(
                    "[{}] k_geom={}, lambda={}: loaded PCA cache ({})".format(
                        dataset_id,
                        k_geom,
                        number_token(lambda_value),
                        reduced.shape[1],
                    ),
                    flush=True,
                )

        matrix_by_lambda = {}
        missing_matrix_lambdas = []
        for lambda_value in missing_pca_lambdas:
            matrix_cache_dir, _, _ = cache_dirs[lambda_value]
            matrix = None
            if settings["cache_intermediates"] and not rebuild_cache:
                matrix = load_banksy_matrix_cache(
                    matrix_cache_dir,
                    matrix_signatures[lambda_value],
                    expression.n_obs,
                    expected_obs_digest,
                )
            if matrix is None:
                missing_matrix_lambdas.append(lambda_value)
            else:
                matrix_by_lambda[lambda_value] = matrix
                print(
                    "[{}] k_geom={}, lambda={}: loaded BANKSY-matrix cache".format(
                        dataset_id, k_geom, number_token(lambda_value)
                    ),
                    flush=True,
                )

        if missing_matrix_lambdas:
            print(
                "\n[{}] constructing BANKSY representations for k_geom={} "
                "and lambdas={}".format(
                    dataset_id,
                    k_geom,
                    [number_token(value) for value in missing_matrix_lambdas],
                ),
                flush=True,
            )
            matrix_started = time.time()
            banksy_dict = initialize_banksy(
                expression,
                coord_keys=("x", "y", "spatial"),
                num_neighbours=int(k_geom),
                nbr_weight_decay=settings["nbr_weight_decay"],
                max_m=settings["max_m"],
                plt_edge_hist=False,
                plt_nbr_weights=False,
                plt_agf_angles=False,
                plt_theta=False,
            )
            banksy_dict, _ = generate_banksy_matrix(
                expression,
                banksy_dict,
                lambda_list=missing_matrix_lambdas,
                max_m=settings["max_m"],
                variance_balance=settings["variance_balance"],
                verbose=False,
            )
            _, decay_entries = find_decay_entries(banksy_dict, settings["nbr_weight_decay"])

            for lambda_value in missing_matrix_lambdas:
                banksy_adata = find_lambda_adata(decay_entries, lambda_value)
                matrix = banksy_adata.X
                matrix = matrix.copy()
                values = matrix.data if sparse.issparse(matrix) else matrix
                if values.size and not np.isfinite(values).all():
                    raise ValueError("BANKSY augmented matrix contains non-finite values")
                matrix_by_lambda[lambda_value] = matrix
                if settings["cache_intermediates"]:
                    matrix_cache_dir, _, _ = cache_dirs[lambda_value]
                    save_banksy_matrix_cache(
                        matrix_cache_dir,
                        matrix,
                        matrix_signatures[lambda_value],
                        expected_obs_digest,
                        time.time() - matrix_started,
                    )
                    print(
                        "[{}] k_geom={}, lambda={}: saved BANKSY-matrix cache".format(
                            dataset_id, k_geom, number_token(lambda_value)
                        ),
                        flush=True,
                    )
            del banksy_dict

        for lambda_value in missing_pca_lambdas:
            pca_started = time.time()
            matrix = matrix_by_lambda[lambda_value]
            if sparse.issparse(matrix):
                matrix = matrix.toarray()
            matrix = np.asarray(matrix, dtype=np.float32)
            actual_pca_dim = min(
                settings["pca_dim"], matrix.shape[0] - 1, matrix.shape[1] - 1
            )
            if actual_pca_dim < 2:
                raise ValueError(
                    "BANKSY matrix {} cannot support at least two PCs".format(matrix.shape)
                )
            print(
                "[{}] k_geom={}, lambda={}: computing PCA({})".format(
                    dataset_id,
                    k_geom,
                    number_token(lambda_value),
                    actual_pca_dim,
                ),
                flush=True,
            )
            pca = PCA(
                n_components=actual_pca_dim,
                svd_solver=settings["pca_svd_solver"],
                random_state=settings["pca_seed"],
            )
            reduced = pca.fit_transform(matrix)
            pca_by_lambda[lambda_value] = reduced
            pca_dim_by_lambda[lambda_value] = int(reduced.shape[1])
            if settings["cache_intermediates"]:
                _, pca_cache_dir, _ = cache_dirs[lambda_value]
                save_pca_cache(
                    pca_cache_dir,
                    reduced,
                    pca_signatures[lambda_value],
                    expected_obs_digest,
                    time.time() - pca_started,
                )
                print(
                    "[{}] k_geom={}, lambda={}: saved PCA cache".format(
                        dataset_id, k_geom, number_token(lambda_value)
                    ),
                    flush=True,
                )
        for lambda_value in missing_graph_lambdas:
            reduced = pca_by_lambda[lambda_value]
            graph_started = time.time()
            print(
                "[{}] k_geom={}, lambda={}: constructing feature-space graph".format(
                    dataset_id, k_geom, number_token(lambda_value)
                ),
                flush=True,
            )
            partitioner = LeidenPartition(
                reduced,
                num_nn=settings["leiden_nn"],
                nns_have_weights=True,
                compute_shared_nn=True,
                filter_shared_nn=True,
                shared_nn_max_rank=settings["shared_nn_max_rank"],
                shared_nn_min_shared_nbrs=settings["shared_nn_min_shared_nbrs"],
                nn_algorithm=settings["nn_algorithm"],
                verbose=False,
            )
            if partitioner.snn_weighted is None:
                raise RuntimeError("BANKSY did not produce the expected weighted SNN graph")
            graph_matrix = partitioner.snn_weighted.tocsr(copy=True)
            graph_by_lambda[lambda_value] = graph_matrix
            if settings["cache_intermediates"]:
                _, _, graph_cache_dir = cache_dirs[lambda_value]
                save_graph_cache(
                    graph_cache_dir,
                    graph_matrix,
                    graph_signatures[lambda_value],
                    expected_obs_digest,
                    reduced.shape[1],
                    time.time() - graph_started,
                )
                print(
                    "[{}] k_geom={}, lambda={}: saved feature-graph cache".format(
                        dataset_id, k_geom, number_token(lambda_value)
                    ),
                    flush=True,
                )
            del partitioner

        for lambda_value, lambda_pending in pending_by_lambda.items():
            graph = csr_to_igraph(graph_by_lambda[lambda_value])
            if graph.vcount() != expression.n_obs:
                raise ValueError(
                    "BANKSY feature graph has {} vertices for {} cells".format(
                        graph.vcount(), expression.n_obs
                    )
                )
            actual_pca_dim = pca_dim_by_lambda[lambda_value]

            for resolution, seed, directory, signature in lambda_pending:
                directory.mkdir(parents=True, exist_ok=True)
                remove_done_marker(directory)
                started = time.time()
                print(
                    "[{}] k_geom={}, lambda={}, resolution={}, seed={}".format(
                        dataset_id,
                        k_geom,
                        number_token(lambda_value),
                        number_token(resolution),
                        seed,
                    ),
                    flush=True,
                )
                dense_labels, modularity = partition_weighted_graph(
                    graph,
                    resolution=resolution,
                    num_iterations=settings["num_iterations"],
                    seed=seed,
                )
                if len(dense_labels) != expression.n_obs:
                    raise ValueError(
                        "Leiden returned {} labels for {} cells".format(
                            len(dense_labels), expression.n_obs
                        )
                    )
                observed_k = int(pd.Series(dense_labels).nunique())
                labels_frame = pd.DataFrame(
                    {
                        "cell_id": expression.obs_names.astype(str),
                        "label": dense_labels.astype(str),
                    }
                )
                labels_path = directory / "labels.csv.gz"
                atomic_dataframe(
                    labels_path,
                    labels_frame,
                    index=False,
                    compression="gzip",
                )
                row = {
                    "dataset_id": dataset_id,
                    "preprocessing_id": preprocessing_id,
                    "k_geom": int(k_geom),
                    "lambda": float(lambda_value),
                    "max_m": settings["max_m"],
                    "nbr_weight_decay": settings["nbr_weight_decay"],
                    "variance_balance": settings["variance_balance"],
                    "pca_dim": int(actual_pca_dim),
                    "pca_seed": settings["pca_seed"],
                    "leiden_nn": settings["leiden_nn"],
                    "resolution": float(resolution),
                    "seed": int(seed),
                    "observed_k": observed_k,
                    "modularity": float(modularity),
                    "runtime_seconds": float(time.time() - started),
                    "labels_path": str(labels_path.resolve()),
                    "status": "completed",
                    "request_signature": signature,
                }
                atomic_json(directory / "metadata.json", row)
                atomic_done(directory / "DONE")
                rebuild_summary(
                    dataset_outdir,
                    allowed_signature_keys=allowed_signature_keys,
                )

    summary = rebuild_summary(dataset_outdir, allowed_signature_keys=allowed_signature_keys)
    run_status.update(
        {
            "status": "completed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "runtime_seconds": float(time.time() - dataset_started),
            "completed_summary_rows": int(len(summary)),
        }
    )
    if settings.get("target_search"):
        run_status["target_search"] = search_reports
    atomic_json(dataset_outdir / "run_status.json", run_status)
    print(
        "[{}] complete: {} rows in {}".format(
            dataset_id, len(summary), dataset_outdir / "summary.csv"
        ),
        flush=True,
    )


def run_dataset(dataset, settings, resume, force, rebuild_cache=False):
    """Run every requested max_m value while keeping one combined summary."""
    dataset_started = time.time()
    dataset_id = dataset["id"]
    dataset_outdir = (
        Path(settings["output_root"]).expanduser().resolve() / METHOD_NAME / dataset_id
    )
    dataset_outdir.mkdir(parents=True, exist_ok=True)
    failures = []
    extra_keys = set()
    search_reports = []

    for max_m in settings["max_ms"]:
        single_settings = dict(settings)
        single_settings["max_m"] = int(max_m)
        print(
            "\n[{}] ===== max_m={} =====".format(dataset_id, max_m),
            flush=True,
        )
        try:
            run_dataset_single_max_m(
                dataset,
                single_settings,
                resume=resume,
                force=force,
                rebuild_cache=rebuild_cache,
                extra_keys=extra_keys,
                search_reports=search_reports,
            )
        except Exception as error:
            failures.append(
                {
                    "max_m": int(max_m),
                    "error": "{}: {}".format(type(error).__name__, error),
                }
            )
            traceback.print_exc()
            if not settings["continue_on_error"]:
                raise

    resolved_input_signature = input_signature(dataset)
    software_signature = cache_software_signature()
    preprocessing = merge_preprocessing(settings, dataset)
    resolved_preprocessing_signature = preprocessing_signature(
        dataset, preprocessing, resolved_input_signature, software_signature
    )
    preprocessing_id = digest_signature(resolved_preprocessing_signature)
    allowed_signature_keys = set()
    for max_m in settings["max_ms"]:
        single_settings = dict(settings)
        single_settings["max_m"] = int(max_m)
        for k_geom, lambda_value, resolution, seed in requested_tasks(single_settings):
            allowed_signature_keys.add(
                signature_key(
                    request_signature(
                        dataset,
                        single_settings,
                        k_geom,
                        lambda_value,
                        resolution,
                        seed,
                        resolved_input_signature=resolved_input_signature,
                        resolved_preprocessing_signature=resolved_preprocessing_signature,
                    )
                )
            )

    allowed_signature_keys.update(extra_keys)
    summary = rebuild_summary(dataset_outdir, allowed_signature_keys=allowed_signature_keys)
    resolved = {
        "dataset": dataset,
        "method": METHOD_NAME,
        "settings": settings,
        "resume": resume,
        "force": force,
        "rebuild_cache": rebuild_cache,
        "preprocessing_id": preprocessing_id,
        "preprocessing_signature": resolved_preprocessing_signature,
    }
    atomic_yaml(dataset_outdir / "resolved_config.yaml", resolved)
    status = {
        "dataset_id": dataset_id,
        "status": "completed_with_errors" if failures else "completed",
        "finished_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.time() - dataset_started),
        "requested_max_ms": [int(value) for value in settings["max_ms"]],
        "completed_summary_rows": int(len(summary)),
        "failures": failures,
        "resume": resume,
        "force": force,
        "rebuild_cache": rebuild_cache,
    }
    if settings.get("target_search"):
        status["target_search"] = search_reports
    atomic_json(dataset_outdir / "run_status.json", status)
    print(
        "[{}] all max_m values complete: {} rows in {}".format(
            dataset_id, len(summary), dataset_outdir / "summary.csv"
        ),
        flush=True,
    )
    return failures
