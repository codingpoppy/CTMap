"""Run CellCharter with an scVI embedding and spatial aggregation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import platform
import re
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


METHOD_NAME = "cellcharter"
SUCCESS_FILE = "SUCCESS"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def load_mapping(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required for YAML configuration files. Install pyyaml "
                "or supply JSON configs."
            ) from exc
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return data


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def stable_hash(payload: Any, length: int = 16) -> str:
    raw = json.dumps(
        jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_npy(path: Path, array: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npy")
    np.save(tmp, array, allow_pickle=False)
    os.replace(tmp, path)


def atomic_sparse_npz(path: Path, matrix: Any) -> None:
    from scipy import sparse

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    sparse.save_npz(tmp, matrix, compressed=True)
    os.replace(tmp, path)


def atomic_labels_npz(path: Path, obs_names: Sequence[str], labels: Sequence[str]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        obs_names=np.asarray(obs_names, dtype=str),
        labels=np.asarray(labels, dtype=str),
    )
    os.replace(tmp, path)


def hash_string_sequence(values: Iterable[Any]) -> str:
    h = hashlib.sha256()
    for value in values:
        raw = str(value).encode("utf-8", errors="surrogatepass")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def hash_ndarray(array: Any) -> str:
    import numpy as np

    arr = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.view(np.uint8))
    return h.hexdigest()


def normalize_int_grid(value: Any, name: str) -> List[int]:
    """Accept lists, comma strings, start:stop[:step], a-b, or range mappings.

    Mapping ``stop`` is inclusive, which is convenient for requested k ranges.
    """
    if isinstance(value, Mapping):
        if "values" in value:
            return normalize_int_grid(value["values"], name)
        missing = {"start", "stop"} - set(value)
        if missing:
            raise ValueError(f"{name} range mapping is missing: {sorted(missing)}")
        start = int(value["start"])
        stop = int(value["stop"])
        step = int(value.get("step", 1))
        if step == 0:
            raise ValueError(f"{name} step cannot be zero")
        end = stop + (1 if step > 0 else -1)
        result = list(range(start, end, step))
    elif isinstance(value, int):
        result = [int(value)]
    elif isinstance(value, (list, tuple)):
        result = [int(v) for v in value]
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            result = []
        elif ":" in text and "," not in text:
            parts = [int(p.strip()) for p in text.split(":")]
            if len(parts) not in {2, 3}:
                raise ValueError(f"Invalid {name} range: {value!r}")
            start, stop = parts[:2]
            step = parts[2] if len(parts) == 3 else 1
            if step == 0:
                raise ValueError(f"{name} step cannot be zero")
            result = list(range(start, stop + (1 if step > 0 else -1), step))
        elif re.fullmatch(r"\s*-?\d+\s*-\s*-?\d+\s*", text):
            left, right = re.split(r"\s*-\s*", text, maxsplit=1)
            start, stop = int(left), int(right)
            step = 1 if stop >= start else -1
            result = list(range(start, stop + step, step))
        else:
            result = [int(p.strip()) for p in text.split(",") if p.strip()]
    else:
        raise TypeError(f"Unsupported {name} specification: {value!r}")

    result = list(dict.fromkeys(result))
    if not result:
        raise ValueError(f"{name} cannot be empty")
    return result


def parse_cli_grid(values: Optional[List[str]], fallback: Any, name: str) -> List[int]:
    if not values:
        return normalize_int_grid(fallback, name)
    flattened: List[int] = []
    for value in values:
        flattened.extend(normalize_int_grid(value, name))
    return list(dict.fromkeys(flattened))


def get_input_path(dataset_cfg: Mapping[str, Any]) -> Path:
    value = dataset_cfg.get(
        "path",
        dataset_cfg.get("adata", dataset_cfg.get("input", dataset_cfg.get("input_h5ad"))),
    )
    if not value:
        raise KeyError("Dataset config requires one of: path, adata, input")
    return Path(str(value)).expanduser().resolve()


def method_output_root(method_cfg: Mapping[str, Any]) -> Path:
    value = method_cfg.get("output_root")
    if not value:
        raise KeyError("Method config requires output_root")
    return Path(str(value)).expanduser().resolve() / METHOD_NAME


def package_version(module: Any) -> str:
    return str(getattr(module, "__version__", "unknown"))


def collect_versions(torch: Any, sc: Any, sq: Any, cc: Any, scvi: Any) -> Dict[str, str]:
    import anndata
    import numpy
    import pandas
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": package_version(numpy),
        "pandas": package_version(pandas),
        "scipy": package_version(scipy),
        "anndata": package_version(anndata),
        "scanpy": package_version(sc),
        "squidpy": package_version(sq),
        "cellcharter": package_version(cc),
        "scvi-tools": package_version(scvi),
        "torch": package_version(torch),
    }


def ensure_spatial(adata: Any, spatial_key: str) -> Any:
    import numpy as np

    if spatial_key not in adata.obsm:
        raise KeyError(
            f"obsm key {spatial_key!r} not found. Available: {list(adata.obsm.keys())}"
        )
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(
            f"adata.obsm[{spatial_key!r}] must be n_cells x >=2; got {coords.shape}"
        )
    if not np.isfinite(coords[:, :2]).all():
        raise ValueError("Filter cells with nonfinite coordinates before benchmarking")
    coords = coords[:, :2].astype(np.float64, copy=False)
    adata.obsm["spatial"] = coords
    return coords


def graph_cache_paths(dataset_dir: Path, graph_key: str) -> Dict[str, Path]:
    root = dataset_dir / "cache" / "graphs" / graph_key
    return {
        "root": root,
        "connectivities": root / "spatial_connectivities.npz",
        "distances": root / "spatial_distances.npz",
        "metadata": root / "metadata.json",
    }


def embedding_cache_paths(dataset_dir: Path, embedding_key: str) -> Dict[str, Path]:
    root = dataset_dir / "cache" / "expression_embeddings" / embedding_key
    return {
        "root": root,
        "matrix": root / "X_scVI.npy",
        "metadata": root / "metadata.json",
    }


def representation_cache_paths(
    dataset_dir: Path, rep_key: str, n_layers: int
) -> Dict[str, Path]:
    root = dataset_dir / "cache" / "representations" / f"n_layers_{n_layers}" / rep_key
    return {
        "root": root,
        "matrix": root / "X_cellcharter.npy",
        "metadata": root / "metadata.json",
    }


def cache_complete(paths: Mapping[str, Path], required: Sequence[str]) -> bool:
    return all(paths[name].is_file() for name in required)


def matrix_is_count_like(matrix: Any, max_values: int = 1_000_000) -> bool:
    """Cheap guard against accidentally feeding log-normalized values to scVI."""
    import numpy as np
    from scipy import sparse

    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).reshape(-1)
    if values.size == 0:
        return True
    if values.size > max_values:
        step = max(1, values.size // max_values)
        values = values[::step][:max_values]
    values = np.asarray(values)
    if not np.all(np.isfinite(values)) or np.min(values) < 0:
        return False
    return bool(np.allclose(values, np.rint(values), rtol=0.0, atol=1e-6))


def resolve_counts_layer(adata: Any, requested: Optional[str]) -> Optional[str]:
    if requested not in {None, "", "null", "None"}:
        key = str(requested)
        if key not in adata.layers:
            raise KeyError(
                f"counts_layer {key!r} not found; layers={list(adata.layers.keys())}"
            )
        matrix = adata.layers[key]
        resolved = key
    elif "counts" in adata.layers:
        matrix = adata.layers["counts"]
        resolved = "counts"
    else:
        matrix = adata.X
        resolved = None
    if not matrix_is_count_like(matrix):
        source = f"layers[{resolved!r}]" if resolved else "adata.X"
        raise ValueError(
            f"{source} is not non-negative integer count data. CellCharter's scVI "
            "workflow requires raw counts; set counts_layer to the correct layer."
        )
    return resolved


def expression_source_signature(
    input_path: Path,
    adata: Any,
    counts_layer: Optional[str],
    obs_hash: str,
) -> Dict[str, Any]:
    stat = input_path.stat()
    return {
        "path": str(input_path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "counts_layer": counts_layer,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "obs_hash": obs_hash,
        "var_hash": hash_string_sequence(adata.var_names.astype(str)),
    }


def load_or_build_expression_embedding(
    adata: Any,
    dataset_dir: Path,
    input_path: Path,
    counts_layer: Optional[str],
    batch_key: Optional[str],
    embedding_cfg: Mapping[str, Any],
    versions: Mapping[str, str],
    sc: Any,
    scvi: Any,
    torch: Any,
    rebuild: bool,
) -> Tuple[Any, str, bool, Dict[str, Any]]:
    import numpy as np

    obs_hash = hash_string_sequence(adata.obs_names.astype(str))
    source = expression_source_signature(input_path, adata, counts_layer, obs_hash)
    payload = {
        "schema": 2,
        "source": source,
        "batch_key": batch_key,
        "batch_hash": hash_string_sequence(adata.obs[batch_key].astype(str))
        if batch_key
        else None,
        "embedding": embedding_cfg,
        "scanpy_version": versions["scanpy"],
        "scvi_tools_version": versions["scvi-tools"],
        "torch_version": versions["torch"],
    }
    key = stable_hash(payload)
    paths = embedding_cache_paths(dataset_dir, key)
    if not rebuild and cache_complete(paths, ["matrix", "metadata"]):
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == key:
            matrix = np.load(paths["matrix"], mmap_mode="r")
            if matrix.shape == (adata.n_obs, int(embedding_cfg["n_latent"])):
                return matrix, key, True, metadata

    matrix = adata.layers[counts_layer] if counts_layer else adata.X
    gene_mask = np.ones(adata.n_vars, dtype=bool)
    min_gene_counts = embedding_cfg.get("min_gene_counts")
    if min_gene_counts not in {None, 0}:
        totals = np.asarray(matrix.sum(axis=0)).reshape(-1)
        gene_mask &= totals >= int(min_gene_counts)
    if not np.any(gene_mask):
        raise ValueError("Expression preprocessing removed every gene")

    work = adata if np.all(gene_mask) else adata[:, gene_mask].copy()
    work_layer = counts_layer
    n_top_genes = embedding_cfg.get("n_top_genes")
    if n_top_genes not in {None, 0} and int(n_top_genes) < work.n_vars:
        sc.pp.highly_variable_genes(
            work,
            n_top_genes=int(n_top_genes),
            flavor=str(embedding_cfg.get("hvg_flavor", "seurat_v3")),
            layer=work_layer,
            subset=True,
        )

    setup_kwargs: Dict[str, Any] = {"batch_key": batch_key}
    if work_layer:
        setup_kwargs["layer"] = work_layer
    scvi.model.SCVI.setup_anndata(work, **setup_kwargs)

    seed = int(embedding_cfg["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    scvi.settings.seed = seed

    init_kwargs = {
        "n_latent": int(embedding_cfg["n_latent"]),
        "gene_likelihood": str(embedding_cfg["gene_likelihood"]),
    }
    model = scvi.model.SCVI(work, **init_kwargs)
    train_kwargs = copy.deepcopy(embedding_cfg.get("train", {}))
    train_kwargs.setdefault("early_stopping", True)
    train_kwargs.setdefault("enable_progress_bar", False)
    train_kwargs["accelerator"] = "gpu"
    train_kwargs["devices"] = 1
    model.train(**train_kwargs)
    latent = np.asarray(model.get_latent_representation(work), dtype=np.float32)
    if latent.shape != (adata.n_obs, int(embedding_cfg["n_latent"])):
        raise RuntimeError(f"Unexpected scVI latent shape: {latent.shape}")

    paths["root"].mkdir(parents=True, exist_ok=True)
    atomic_npy(paths["matrix"], latent)
    metadata = {
        **payload,
        "fingerprint": key,
        "shape": list(latent.shape),
        "dtype": str(latent.dtype),
        "n_genes_used": int(work.n_vars),
        "var_hash_used": hash_string_sequence(work.var_names.astype(str)),
        "created_at": utc_now(),
    }
    atomic_json(
        paths["metadata"],
        metadata,
    )
    del model
    torch.cuda.empty_cache()
    return np.load(paths["matrix"], mmap_mode="r"), key, False, metadata


def call_spatial_neighbors(sq: Any, adata: Any, sample_key: Optional[str]) -> None:
    params = inspect.signature(sq.gr.spatial_neighbors).parameters
    kwargs: Dict[str, Any] = {"coord_type": "generic", "delaunay": True}
    if "spatial_key" in params:
        kwargs["spatial_key"] = "spatial"
    if sample_key:
        if "library_key" not in params:
            raise RuntimeError(
                "This Squidpy version does not expose library_key in spatial_neighbors; "
                "upgrade Squidpy or provide one tissue section per AnnData file."
            )
        kwargs["library_key"] = sample_key
    sq.gr.spatial_neighbors(adata, **kwargs)


def load_or_build_graph(
    adata: Any,
    dataset_dir: Path,
    coords_hash: str,
    obs_hash: str,
    sample_key: Optional[str],
    sample_hash: Optional[str],
    distance_percentile: float,
    sq: Any,
    cc: Any,
    versions: Mapping[str, str],
    rebuild: bool,
) -> Tuple[str, bool]:
    from scipy import sparse

    payload = {
        "schema": 1,
        "obs_hash": obs_hash,
        "coords_hash": coords_hash,
        "n_obs": int(adata.n_obs),
        "coord_type": "generic",
        "delaunay": True,
        "sample_key": sample_key,
        "sample_hash": sample_hash,
        "distance_percentile": float(distance_percentile),
        "squidpy_version": versions["squidpy"],
        "cellcharter_version": versions["cellcharter"],
    }
    key = stable_hash(payload)
    paths = graph_cache_paths(dataset_dir, key)
    if not rebuild and cache_complete(paths, ["connectivities", "distances", "metadata"]):
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == key:
            conn = sparse.load_npz(paths["connectivities"]).tocsr()
            dist = sparse.load_npz(paths["distances"]).tocsr()
            if conn.shape == (adata.n_obs, adata.n_obs) and dist.shape == conn.shape:
                adata.obsp["spatial_connectivities"] = conn
                adata.obsp["spatial_distances"] = dist
                return key, True

    call_spatial_neighbors(sq, adata, sample_key)
    cc.gr.remove_long_links(adata, distance_percentile=float(distance_percentile))
    conn = adata.obsp["spatial_connectivities"].tocsr()
    dist = adata.obsp["spatial_distances"].tocsr()
    paths["root"].mkdir(parents=True, exist_ok=True)
    atomic_sparse_npz(paths["connectivities"], conn)
    atomic_sparse_npz(paths["distances"], dist)
    atomic_json(paths["metadata"], {**payload, "fingerprint": key, "created_at": utc_now()})
    return key, False


def aggregate_representation(
    cc: Any, adata: Any, embedding: Any, n_layers: int, aggregation: str
) -> Any:
    import numpy as np
    from scipy import sparse

    adata.obsm["X_scVI"] = np.asarray(embedding, dtype=np.float32)
    out_key = f"X_cellcharter_build_L{n_layers}"
    result = cc.gr.aggregate_neighbors(
        adata,
        n_layers=int(n_layers),
        aggregations=aggregation,
        use_rep="X_scVI",
        out_key=out_key,
        copy=True,
    )
    if result is None:
        cc.gr.aggregate_neighbors(
            adata,
            n_layers=int(n_layers),
            aggregations=aggregation,
            use_rep="X_scVI",
            out_key=out_key,
            copy=False,
        )
        result = adata.obsm.pop(out_key)
    if sparse.issparse(result):
        result = result.toarray()
    return np.asarray(result, dtype=np.float32)


def representation_fingerprint(
    graph_key: str,
    embedding_key: str,
    n_layers: int,
    aggregation: str,
    cellcharter_version: str,
) -> str:
    return stable_hash(
        {
            "schema": 1,
            "graph_fingerprint": graph_key,
            "embedding_fingerprint": embedding_key,
            "n_layers": int(n_layers),
            "aggregation": aggregation,
            "cellcharter_version": cellcharter_version,
        }
    )


def prepare_representations(
    adata: Any,
    dataset_dir: Path,
    embedding: Any,
    n_layers_values: Sequence[int],
    graph_key: str,
    embedding_key: str,
    aggregation: str,
    cc: Any,
    cellcharter_version: str,
    rebuild: bool,
) -> Tuple[Dict[int, Any], Dict[int, Dict[str, Any]]]:
    import numpy as np

    if any(layer < 0 for layer in n_layers_values):
        raise ValueError("n_layers values must be >= 0")
    representations: Dict[int, Any] = {}
    cache_info: Dict[int, Dict[str, Any]] = {}
    missing: List[int] = []
    paths_by_layer: Dict[int, Dict[str, Path]] = {}
    keys_by_layer: Dict[int, str] = {}

    for layer in n_layers_values:
        key = representation_fingerprint(
            graph_key, embedding_key, layer, aggregation, cellcharter_version
        )
        keys_by_layer[layer] = key
        paths = representation_cache_paths(dataset_dir, key, layer)
        paths_by_layer[layer] = paths
        if not rebuild and cache_complete(paths, ["matrix", "metadata"]):
            metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            if metadata.get("fingerprint") == key:
                array = np.load(paths["matrix"], mmap_mode="r")
                if array.shape[0] == adata.n_obs:
                    representations[layer] = array
                    cache_info[layer] = {
                        "cache_hit": True,
                        "fingerprint": key,
                        "path": str(paths["matrix"]),
                    }
                    continue
        missing.append(layer)

    if not missing:
        return representations, cache_info

    # CellCharter concatenates focal | 1-hop | ... | L-hop blocks. Compute the
    # largest missing/requested depth once, then persist the requested prefixes.
    max_layer = max(n_layers_values)
    if max_layer in representations:
        max_rep = np.asarray(representations[max_layer])
    elif max_layer == 0:
        max_rep = np.asarray(embedding, dtype=np.float32)
    else:
        max_rep = aggregate_representation(cc, adata, embedding, max_layer, aggregation)

    block_width = int(embedding.shape[1])
    expected_width = block_width * (max_layer + 1)
    can_slice = max_rep.shape[1] == expected_width

    for layer in missing:
        if layer == max_layer:
            rep = max_rep
        elif can_slice:
            rep = max_rep[:, : block_width * (layer + 1)]
        elif layer == 0:
            rep = np.asarray(embedding, dtype=np.float32)
        else:
            rep = aggregate_representation(cc, adata, embedding, layer, aggregation)
        rep = np.asarray(rep, dtype=np.float32)
        paths = paths_by_layer[layer]
        paths["root"].mkdir(parents=True, exist_ok=True)
        atomic_npy(paths["matrix"], rep)
        atomic_json(
            paths["metadata"],
            {
                "schema": 1,
                "fingerprint": keys_by_layer[layer],
                "graph_fingerprint": graph_key,
                "embedding_fingerprint": embedding_key,
                "n_layers": layer,
                "aggregation": aggregation,
                "shape": list(rep.shape),
                "dtype": str(rep.dtype),
                "derived_from_max_layer": max_layer
                if layer != max_layer and can_slice
                else None,
                "created_at": utc_now(),
            },
        )
        representations[layer] = np.load(paths["matrix"], mmap_mode="r")
        cache_info[layer] = {
            "cache_hit": False,
            "fingerprint": keys_by_layer[layer],
            "path": str(paths["matrix"]),
        }
    return representations, cache_info


def edge_homogeneity(connectivities: Any, labels: Sequence[str]) -> float:
    import numpy as np
    from scipy import sparse

    coo = sparse.triu(connectivities.tocsr(), k=1).tocoo()
    if coo.nnz == 0:
        return float("nan")
    values = np.asarray(labels).astype(str)
    return float(np.mean(values[coo.row] == values[coo.col]))


def run_directory(dataset_dir: Path, n_layers: int, k: int, seed: int) -> Path:
    return dataset_dir / f"n_layers_{n_layers}" / f"k_{k}" / f"seed_{seed}"


def run_fingerprint(
    rep_fingerprint: str, k: int, seed: int, model_cfg: Mapping[str, Any]
) -> str:
    return stable_hash(
        {
            "schema": 1,
            "representation_fingerprint": rep_fingerprint,
            "k": int(k),
            "seed": int(seed),
            "model": model_cfg,
        }
    )


def completed_run(
    run_dir: Path, expected_fingerprint: str, require_model: bool = False
) -> bool:
    metrics_path = run_dir / "metrics.json"
    labels_path = run_dir / "labels.npz"
    success_path = run_dir / SUCCESS_FILE
    if not (metrics_path.is_file() and labels_path.is_file() and success_path.is_file()):
        return False
    if require_model and not (run_dir / "model").is_dir():
        return False
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        metrics.get("status") == "success"
        and metrics.get("run_fingerprint") == expected_fingerprint
    )


def remove_known_run_outputs(run_dir: Path) -> None:
    for name in [
        "labels.npz",
        "metrics.json",
        "resolved_config.json",
        SUCCESS_FILE,
        "error.txt",
    ]:
        path = run_dir / name
        if path.exists():
            path.unlink()
    model_dir = run_dir / "model"
    if model_dir.is_dir():
        shutil.rmtree(model_dir)


def load_metric_rows(planned_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in planned_dirs:
        path = run_dir / "metrics.json"
        if not path.is_file():
            continue
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows.append(row)
    return rows


def discover_run_dirs(result_dir: Path) -> List[Path]:
    return sorted(
        {path.parent for path in result_dir.glob("n_layers_*/k_*/seed_*/metrics.json")}
    )


def write_incremental_tables(dataset_dir: Path, planned_dirs: Sequence[Path]) -> None:
    import pandas as pd

    rows = load_metric_rows(planned_dirs)
    summary_path = dataset_dir / "summary.csv"
    if rows:
        summary = pd.DataFrame(rows)
        order = [c for c in ["n_layers", "requested_k", "seed"] if c in summary]
        if order:
            summary = summary.sort_values(order)
        tmp = summary_path.with_name(f".{summary_path.name}.tmp-{os.getpid()}")
        summary.to_csv(tmp, index=False)
        os.replace(tmp, summary_path)

    elif not summary_path.exists():
        atomic_text(summary_path, "")


def write_status(
    dataset_dir: Path,
    dataset_id: str,
    planned_dirs: Sequence[Path],
    failures: int,
) -> None:
    rows = load_metric_rows(planned_dirs)
    successes = sum(row.get("status") == "success" for row in rows)
    failed_rows = sum(row.get("status") == "failed" for row in rows)
    atomic_json(
        dataset_dir / "run_status.json",
        {
            "dataset_id": dataset_id,
            "method": METHOD_NAME,
            "planned": len(planned_dirs),
            "completed": successes,
            "failed_checkpoints": failed_rows,
            "failures_this_invocation": failures,
            "remaining": max(0, len(planned_dirs) - successes),
            "updated_at": utc_now(),
        },
    )


def resolve_execution_config(
    args: argparse.Namespace, method_cfg: Mapping[str, Any]
) -> Dict[str, Any]:
    grid = method_cfg.get("grid", {})
    graph = method_cfg.get("graph", {})
    features = method_cfg.get("features", {})
    expression = method_cfg.get("expression", {})
    model = method_cfg.get("model", {})
    execution = method_cfg.get("execution", {})
    cache = method_cfg.get("cache", {})

    ks = parse_cli_grid(args.ks, grid.get("ks", {"start": 2, "stop": 120, "step": 1}), "ks")
    n_layers = parse_cli_grid(args.n_layers, grid.get("n_layers", [3]), "n_layers")
    seeds = parse_cli_grid(args.seeds, grid.get("seeds", [0]), "seeds")
    if any(k < 2 for k in ks):
        raise ValueError("All requested k values must be >= 2")
    if any(layer < 0 for layer in n_layers):
        raise ValueError("All n_layers values must be >= 0")
    if int(expression.get("n_latent", 10)) < 1:
        raise ValueError("expression.n_latent must be >= 1")

    trainer_params = copy.deepcopy(model.get("trainer_params", {}))
    trainer_params.setdefault("enable_progress_bar", False)
    trainer_params.setdefault("logger", False)
    trainer_params["accelerator"] = "gpu"
    trainer_params["devices"] = 1

    return {
        "ks": ks,
        "n_layers": n_layers,
        "seeds": seeds,
        "distance_percentile": float(graph.get("distance_percentile", 99.0)),
        "aggregation": str(features.get("aggregation", "mean")),
        "expression": {
            "counts_layer": expression.get("counts_layer"),
            # Preserve all cells so outputs remain aligned with every other
            # benchmark method. Gene filtering does not change observation IDs.
            "min_gene_counts": expression.get("min_gene_counts", 3),
            "n_top_genes": expression.get("n_top_genes"),
            "hvg_flavor": str(expression.get("hvg_flavor", "seurat_v3")),
            "n_latent": int(expression.get("n_latent", 10)),
            "gene_likelihood": str(expression.get("gene_likelihood", "zinb")),
            "seed": int(expression.get("seed", 0)),
            "train": copy.deepcopy(expression.get("train", {})),
        },
        "model": {
            "covariance_type": str(model.get("covariance_type", "full")),
            "init_strategy": str(model.get("init_strategy", "kmeans")),
            "convergence_tolerance": float(model.get("convergence_tolerance", 0.001)),
            "covariance_regularization": float(model.get("covariance_regularization", 1e-6)),
            "batch_size": None
            if model.get("batch_size") in {None, 0, "null"}
            else int(model["batch_size"]),
            "trainer_params": trainer_params,
        },
        "resume": execution.get("resume", True) if args.resume is None else args.resume,
        "save_models": bool(execution.get("save_models", False)),
        "rebuild_cache": bool(cache.get("rebuild", False)) or args.rebuild_cache,
    }


def process_dataset(
    dataset_id: str,
    dataset_cfg: Dict[str, Any],
    method_cfg: Dict[str, Any],
    run_cfg: Dict[str, Any],
    args: argparse.Namespace,
) -> int:
    import numpy as np
    import scanpy as sc
    import scvi
    import squidpy as sq
    import torch
    import cellcharter as cc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CellCharter production runs require CUDA, but torch.cuda.is_available() is False. "
            "Check the GPU allocation, CUDA_VISIBLE_DEVICES, and the CellCharter environment."
        )

    versions = collect_versions(torch, sc, sq, cc, scvi)
    output_root = method_output_root(method_cfg)
    dataset_dir = output_root / safe_name(dataset_id)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    input_path = get_input_path(dataset_cfg)
    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset input not found: {input_path}")
    spatial_key = str(dataset_cfg.get("spatial_key", "spatial"))
    sample_key_raw = dataset_cfg.get("sample_key", dataset_cfg.get("batch_key"))
    sample_key = None if sample_key_raw in {None, "", "null"} else str(sample_key_raw)

    started = time.time()
    print(f"\n[{dataset_id}] loading {input_path}", flush=True)
    adata = sc.read_h5ad(input_path)
    if sample_key and sample_key not in adata.obs:
        raise KeyError(f"sample_key {sample_key!r} not found in adata.obs")
    if not adata.obs_names.is_unique:
        raise ValueError("Use unique cell identifiers")
    coords = ensure_spatial(adata, spatial_key)
    obs_names = adata.obs_names.astype(str)
    obs_hash = hash_string_sequence(obs_names)
    coords_hash = hash_ndarray(coords)
    sample_hash = (
        hash_string_sequence(adata.obs[sample_key].astype(str)) if sample_key else None
    )
    requested_counts_layer = dataset_cfg.get(
        "counts_layer", run_cfg["expression"].get("counts_layer")
    )
    counts_layer = resolve_counts_layer(adata, requested_counts_layer)

    input_stat = input_path.stat()
    input_fingerprint = {
        "path": str(input_path),
        "size": int(input_stat.st_size),
        "mtime_ns": int(input_stat.st_mtime_ns),
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "obs_hash": obs_hash,
        "coords_hash": coords_hash,
        "var_hash": hash_string_sequence(adata.var_names.astype(str)),
        "counts_layer": counts_layer,
        "sample_hash": sample_hash,
    }

    embedding, embedding_key, embedding_hit, embedding_metadata = (
        load_or_build_expression_embedding(
            adata,
            dataset_dir,
            input_path,
            counts_layer,
            sample_key,
            run_cfg["expression"],
            versions,
            sc,
            scvi,
            torch,
            run_cfg["rebuild_cache"],
        )
    )
    print(
        f"[{dataset_id}] scVI embedding: {embedding.shape}; "
        f"cache={'hit' if embedding_hit else 'built'}",
        flush=True,
    )

    graph_key, graph_hit = load_or_build_graph(
        adata,
        dataset_dir,
        coords_hash,
        obs_hash,
        sample_key,
        sample_hash,
        run_cfg["distance_percentile"],
        sq,
        cc,
        versions,
        run_cfg["rebuild_cache"],
    )
    print(
        f"[{dataset_id}] spatial graph: cache={'hit' if graph_hit else 'built'}", flush=True
    )

    representations, rep_cache_info = prepare_representations(
        adata,
        dataset_dir,
        embedding,
        run_cfg["n_layers"],
        graph_key,
        embedding_key,
        run_cfg["aggregation"],
        cc,
        versions["cellcharter"],
        run_cfg["rebuild_cache"],
    )
    for layer in run_cfg["n_layers"]:
        info = rep_cache_info[layer]
        print(
            f"[{dataset_id}] n_layers={layer} representation {representations[layer].shape}; "
            f"cache={'hit' if info['cache_hit'] else 'built'}",
            flush=True,
        )

    variant_payload = {
        "schema": 1,
        "embedding_fingerprint": embedding_key,
        "graph_fingerprint": graph_key,
        "aggregation": run_cfg["aggregation"],
        "model": run_cfg["model"],
    }
    variant_key = stable_hash(variant_payload)
    result_dir = dataset_dir / "variants" / variant_key
    result_dir.mkdir(parents=True, exist_ok=True)

    planned_runs: List[Tuple[int, int, int, Path]] = []
    for layer in run_cfg["n_layers"]:
        for k in run_cfg["ks"]:
            for seed in run_cfg["seeds"]:
                planned_runs.append(
                    (layer, k, seed, run_directory(result_dir, layer, k, seed))
                )
    planned_dirs = [item[3] for item in planned_runs]
    print(f"[{dataset_id}] planned grid points: {len(planned_runs)} (sequential)", flush=True)

    resolved_dataset_cfg = {
        **dataset_cfg,
        "dataset_id": dataset_id,
        "input_fingerprint": input_fingerprint,
    }
    resolved_method_cfg = {**method_cfg, "resolved_run": run_cfg, "versions": versions}
    atomic_json(result_dir / "resolved_dataset_config.json", resolved_dataset_cfg)
    atomic_json(result_dir / "resolved_method_config.json", resolved_method_cfg)
    atomic_json(
        dataset_dir / "latest_variant.json",
        {
            "variant": variant_key,
            "variant_dir": str(result_dir),
            "variant_fingerprint": variant_payload,
            "embedding_metadata": embedding_metadata,
            "updated_at": utc_now(),
        },
    )

    failures = 0
    skipped = 0
    for index, (layer, k, seed, current_dir) in enumerate(planned_runs, start=1):
        rep_info = rep_cache_info[layer]
        fingerprint = run_fingerprint(rep_info["fingerprint"], k, seed, run_cfg["model"])
        column = safe_name(f"cellcharter_L{layer}_k{k}_seed{seed}")
        if (
            not args.force
            and run_cfg["resume"]
            and completed_run(current_dir, fingerprint, require_model=run_cfg["save_models"])
        ):
            skipped += 1
            print(
                f"[{dataset_id}] [{index}/{len(planned_runs)}] resume skip: {column}",
                flush=True,
            )
            continue

        current_dir.mkdir(parents=True, exist_ok=True)
        remove_known_run_outputs(current_dir)
        run_started = time.time()
        model_cfg = run_cfg["model"]
        resolved_run = {
            "dataset_id": dataset_id,
            "n_layers": layer,
            "requested_k": k,
            "seed": seed,
            "column": column,
            "run_fingerprint": fingerprint,
            "representation_fingerprint": rep_info["fingerprint"],
            "graph_fingerprint": graph_key,
            "embedding_fingerprint": embedding_key,
            "variant": variant_key,
            "aggregation": run_cfg["aggregation"],
            "distance_percentile": run_cfg["distance_percentile"],
            "covariance_type": model_cfg["covariance_type"],
            "init_strategy": model_cfg["init_strategy"],
            "convergence_tolerance": model_cfg["convergence_tolerance"],
            "covariance_regularization": model_cfg["covariance_regularization"],
            "batch_size": model_cfg["batch_size"],
            "accelerator": "gpu",
            "graph_cache_hit": graph_hit,
            "embedding_cache_hit": embedding_hit,
            "representation_cache_hit": rep_info["cache_hit"],
            "cellcharter_version": versions["cellcharter"],
            "squidpy_version": versions["squidpy"],
            "torch_version": versions["torch"],
            "python_version": versions["python"],
        }
        atomic_json(
            current_dir / "resolved_config.json",
            {**resolved_run, "model": model_cfg, "versions": versions},
        )
        print(f"[{dataset_id}] [{index}/{len(planned_runs)}] fitting {column}", flush=True)

        rep_obsm_key = f"X_cellcharter_L{layer}"
        adata.obsm[rep_obsm_key] = np.asarray(representations[layer], dtype=np.float32)
        model = None
        try:
            model = cc.tl.Cluster(
                n_clusters=int(k),
                covariance_type=model_cfg["covariance_type"],
                init_strategy=model_cfg["init_strategy"],
                convergence_tolerance=model_cfg["convergence_tolerance"],
                covariance_regularization=model_cfg["covariance_regularization"],
                random_state=int(seed),
                batch_size=model_cfg["batch_size"],
                trainer_params=model_cfg["trainer_params"],
            )
            model.fit(adata, use_rep=rep_obsm_key)
            labels = np.asarray(model.predict(adata, use_rep=rep_obsm_key)).astype(str)
            atomic_labels_npz(current_dir / "labels.npz", obs_names, labels)
            if run_cfg["save_models"]:
                model.save(current_dir / "model")
            elapsed = time.time() - run_started
            metrics = {
                **resolved_run,
                "method": "CellCharter",
                "status": "success",
                "observed_k": int(len(np.unique(labels))),
                "nll": float(getattr(model, "nll_", np.nan)),
                "num_iter": int(getattr(model, "num_iter_", -1))
                if getattr(model, "num_iter_", None) is not None
                else -1,
                "converged": bool(getattr(model, "converged_", False)),
                "edge_homogeneity": edge_homogeneity(
                    adata.obsp["spatial_connectivities"], labels
                ),
                "runtime_seconds": elapsed,
                "completed_at": utc_now(),
                "labels_path": str(current_dir / "labels.npz"),
                "model_path": str(current_dir / "model") if run_cfg["save_models"] else None,
                "gpu_name": torch.cuda.get_device_name(0),
            }
            atomic_json(current_dir / "metrics.json", metrics)
            atomic_text(current_dir / SUCCESS_FILE, f"{utc_now()}\n")
        except Exception as exc:
            failures += 1
            error_text = traceback.format_exc()
            atomic_text(current_dir / "error.txt", error_text)
            atomic_json(
                current_dir / "metrics.json",
                {
                    **resolved_run,
                    "method": "CellCharter",
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "runtime_seconds": time.time() - run_started,
                    "completed_at": utc_now(),
                },
            )
            print(error_text, flush=True)
        finally:
            if model is not None:
                del model
            torch.cuda.empty_cache()
            write_incremental_tables(result_dir, discover_run_dirs(result_dir))
            write_status(result_dir, dataset_id, planned_dirs, failures)

    write_incremental_tables(result_dir, discover_run_dirs(result_dir))
    write_status(result_dir, dataset_id, planned_dirs, failures)
    print(
        f"[{dataset_id}] finished in {(time.time() - started) / 60:.2f} min; "
        f"resume-skipped={skipped}, failures={failures}",
        flush=True,
    )
    return failures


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
    parser.add_argument("--ks", action="append", help="Override domain counts, e.g. 2:5")
    parser.add_argument(
        "--n-layers", action="append", help="Override cumulative neighborhood depths"
    )
    parser.add_argument("--seeds", action="append", help="Override GMM initialization seeds")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--force", action="store_true", help="Refit matching checkpoints")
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
    method_cfg = load_mapping(cfg_path)
    if args.output_root:
        method_cfg["output_root"] = str(args.output_root)
    dataset_cfg = {"path": str(input_path), "spatial_key": "spatial"}
    if args.dry_run:
        print("Input:", input_path, "(found)" if input_path.is_file() else "(missing)")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    run_cfg = resolve_execution_config(args, method_cfg)
    if args.dry_run:
        grid_size = len(run_cfg["ks"]) * len(run_cfg["n_layers"]) * len(run_cfg["seeds"])
        print("Output:", method_output_root(method_cfg) / dataset_id)
        print("Domain counts:", run_cfg["ks"])
        print("Neighborhood layers:", run_cfg["n_layers"])
        print("Model seeds:", run_cfg["seeds"])
        print("Grid points:", grid_size)
        return 0
    failures = process_dataset(dataset_id, dataset_cfg, method_cfg, run_cfg, args)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
