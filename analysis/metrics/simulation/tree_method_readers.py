"""Read completed CTMap fits and Novae hierarchy cuts from the simulation runners."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd


CTMAP_CUT = re.compile(r"CTMap_leaf_k(\d+)(_clean)?$")
NOVAE_CUT = re.compile(r"k_(\d+)$")


@dataclass
class TreeRun:
    run_id: str
    source: Path
    parameters: dict = field(default_factory=dict)
    partitions: dict = field(default_factory=dict)
    requested_ks: dict = field(default_factory=dict)
    hierarchy_partitions: dict = field(default_factory=dict)
    linkage: object = None
    leaf_order: object = None
    error: str = None
    hierarchy_error: str = None
    issues: list = field(default_factory=list)


def _json(path):
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return metadata


def _is_ctmap_label(name):
    return name == "CTMap_leaf" or CTMAP_CUT.fullmatch(str(name)) is not None


def _label_series(series):
    # The CTMap long exporter stringifies missing labels before writing the CSV.
    return series.astype("string").replace(["", "nan", "NaN", "<NA>"], pd.NA)


def _check_cell_ids(index, source):
    if index.has_duplicates or index.isna().any() or (index == "").any():
        raise ValueError(f"Blank or duplicated cell IDs in {source}")


def _ctmap_labels(folder):
    path = folder / "obs_labels.csv"
    if path.is_file():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                            usecols=lambda col: col == "cell_id" or _is_ctmap_label(col))
        frame = frame.set_index("cell_id")
        _check_cell_ids(frame.index, path)
        return path, {name: _label_series(frame[name]) for name in frame}
    path = folder / "labels.csv"
    if path.is_file():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                            usecols=["cell_id", "label", "label_col"])
        result = {}
        for name, rows in frame.groupby("label_col", sort=False):
            if _is_ctmap_label(name):
                labels = rows.set_index("cell_id")["label"]
                _check_cell_ids(labels.index, path)
                result[name] = _label_series(labels)
        return path, result
    path = folder / "ctmap_light.h5ad"
    if path.is_file():
        import anndata as ad

        adata = ad.read_h5ad(path, backed="r")
        try:
            _check_cell_ids(adata.obs_names, path)
            return path, {name: _label_series(adata.obs[name].copy())
                          for name in adata.obs if _is_ctmap_label(name)}
        finally:
            adata.file.close()
    raise FileNotFoundError(f"No CTMap label export in {folder}")


def _ctmap_tree(folder):
    # The pipeline writes the count table in exactly the row order used for linkage.
    tree_path = folder / "tree_linkage_jsd.csv"
    counts_path = folder / "leaf_by_hierarchy_cell_type_counts.csv"
    if tree_path.is_file() and counts_path.is_file():
        counts = pd.read_csv(counts_path, dtype=str, keep_default_na=False, usecols=[0])
        leaf_order = counts.iloc[:, 0].tolist()
        linkage = (np.loadtxt(tree_path, delimiter=",", ndmin=2)
                   if tree_path.stat().st_size else np.empty((0, 4)))
        return linkage, leaf_order
    light_path = folder / "ctmap_light.h5ad"
    if light_path.is_file():
        import anndata as ad

        adata = ad.read_h5ad(light_path, backed="r")
        try:
            native = adata.uns.get("CTMap", {})
            if "tree_linkage" in native and "leaf_by_hierarchy_cell_type_counts" in native:
                order = native["leaf_by_hierarchy_cell_type_counts"].index.astype(str)
                tree = np.asarray(native["tree_linkage"], dtype=float).reshape(-1, 4)
                return tree, order.tolist()
        finally:
            adata.file.close()
    from joblib import load

    # Legacy runs may require their CTMap package to load the saved result object.
    result = load(folder / "results.pkl")
    return np.asarray(result["tree"], dtype=float), [str(x) for x in result["cluster_order"]]


def _fill_missing_ctmap_cuts(run, leaf):
    """Materialize absent raw cuts using the saved merge order, including tied heights."""
    from scipy.cluster.hierarchy import is_valid_linkage

    order = run.leaf_order
    if len(set(order)) != len(order) or set(leaf.dropna()) != set(order):
        raise ValueError("Native leaf labels and saved linkage order disagree")
    if run.linkage.shape != (len(order) - 1, 4):
        raise ValueError("Saved linkage and leaf order have incompatible dimensions")
    if len(order) > 1:
        is_valid_linkage(run.linkage, throw=True)
    wanted = {k for k in range(2, min(len(order), 6))
              if f"CTMap_leaf_k{k}" not in run.partitions}
    if not wanted:
        return
    active = np.arange(len(order))
    for step, row in enumerate(run.linkage):
        left, right = map(int, row[:2])
        active[(active == left) | (active == right)] = len(order) + step
        k = len(order) - step - 1
        if k in wanted:
            key = f"CTMap_leaf_k{k}_from_linkage"
            run.partitions[key] = leaf.map(dict(zip(order, active))).astype("Int64").astype("string")
            run.requested_ks[key] = k


def _same_partition(first, second):
    if not first.index.equals(second.index):
        if set(first.index) != set(second.index):
            return False
        second = second.reindex(first.index)
    if not first.isna().equals(second.isna()):
        return False
    pairs = pd.concat([first, second], axis=1).dropna().drop_duplicates()
    return not (pairs.iloc[:, 0].duplicated().any() or pairs.iloc[:, 1].duplicated().any())


def _ctmap_folders(root):
    artifacts = {"obs_labels.csv", "labels.csv", "ctmap_light.h5ad", "run_info.json"}
    for directory, children, files in os.walk(root):
        # These directories contain derived exports or copies, not independent fits.
        children[:] = sorted(p for p in children if p not in
                             {"cache", "cleanup", "logs", "viewer", "viewer_files", "shared"}
                             and not p.startswith("."))
        if artifacts.intersection(files):
            yield Path(directory)


def _read_ctmap(folder, root):
    run = TreeRun(folder.relative_to(root).as_posix(), folder)
    try:
        info_path = folder / "run_info.json"
        if info_path.is_file():
            info = _json(info_path)
            if info.get("status") != "completed":
                raise ValueError(f"CTMap run status is {info.get('status')!r}")
            run.parameters.update({key: info[key] for key in ("run_name", "mode", "seed") if key in info})
        marker = folder / ".ctmap_batch_complete.json"
        config = {}
        if marker.is_file():
            config = _json(marker).get("signature", {}).get("resolved", {})
        config_path = folder / "config_used.yaml"
        if "recommended_f" not in config and config_path.is_file():
            try:
                import yaml
            except ImportError:
                pass  # Optional for reading configuration from legacy standalone fits.
            else:
                try:
                    with config_path.open() as handle:
                        saved_config = yaml.safe_load(handle)
                    if isinstance(saved_config, dict):
                        config = {**saved_config, **config}
                except (OSError, yaml.YAMLError) as exc:
                    run.issues.append(f"Could not read optional CTMap configuration: {exc}")
        run.parameters.update({key: config[key] for key in
                               ("run_name", "seed", "n_clusters", "f", "recommended_f", "alpha",
                                "beta", "regularization", "entropy_floor") if key in config})
        run.source, labels = _ctmap_labels(folder)
        if not labels:
            raise ValueError("No CTMap leaf labels or hierarchy cuts found")
        leaf = labels.get("CTMap_leaf")
        for name, values in labels.items():
            cut = CTMAP_CUT.fullmatch(name)
            if cut:
                run.partitions[name] = values
                run.requested_ks[name] = int(cut.group(1))
        if leaf is not None:
            realized_leaves = leaf.nunique(dropna=True)
            raw_cut = run.partitions.get(f"CTMap_leaf_k{realized_leaves}")
            # At the finest rank the pipeline often exports the same partition twice.
            if raw_cut is None or not _same_partition(leaf, raw_cut):
                run.partitions["CTMap_leaf"] = leaf
                run.requested_ks["CTMap_leaf"] = run.parameters.get("n_clusters")
            # The benchmark compares the entire native tree to the five-region design.
            # A non-five-leaf fit must reach the scorer, which records it as unmatched.
            run.hierarchy_partitions = {5: leaf}
        else:
            run.hierarchy_error = "Missing native CTMap_leaf labels"
        if leaf is not None:
            try:
                run.linkage, run.leaf_order = _ctmap_tree(folder)
                _fill_missing_ctmap_cuts(run, leaf)
            except Exception as exc:
                run.hierarchy_error = f"Could not read CTMap fitted tree in {folder}: {exc}"
    except Exception as exc:
        run.error = f"{folder}: {exc}"
    return run


def _novae_fit(runs, signature, root):
    if signature not in runs:
        runs[signature] = TreeRun(signature or "shared", root,
                                  parameters={"inference_signature": signature})
    return runs[signature]


def _novae_signature(metadata):
    value = metadata.get("inference_signature")
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Invalid Novae inference_signature")
    return value


def _add_novae_cache(root, runs, problems):
    shared = root / "shared"
    marker = shared / "_INFERENCE_SUCCESS.json"
    if not marker.is_file():
        return
    signature = None
    try:
        success = _json(marker)
        metadata = _json(shared / "inference_metadata.json")
        signature = _novae_signature(metadata)
        if (not signature or _novae_signature(success) != signature
                or success.get("status") != "complete"):
            raise ValueError("Cached Novae inference lacks matching completed, signed metadata")
        run = _novae_fit(runs, signature, root)
        wanted = {2, 3, 4, 5} - run.hierarchy_partitions.keys()
        if not wanted:
            return
        source = shared / "leaf_assignments.csv"
        frame = pd.read_csv(source, usecols=["cell_id", "novae_leaf"], dtype=str, keep_default_na=False)
        leaves = _label_series(frame.set_index("cell_id")["novae_leaf"])
        _check_cell_ids(leaves.index, source)
        observed = leaves.dropna()
        if observed.empty or not observed.str.fullmatch(r"[A-Za-z]?[0-9]+").all():
            raise ValueError(f"Missing or malformed Novae prototype labels in {source}")
        indices = observed.str.extract(r"([0-9]+)$", expand=False).to_numpy(dtype=np.int64)
        active = np.unique(indices)
        with np.load(shared / "hierarchy.npz", allow_pickle=False) as archive:
            levels = archive["clusters_levels"]
        if levels.ndim != 2 or not len(levels) or active.max() >= levels.shape[1]:
            raise ValueError("Stored prototype hierarchy and observed leaf indices disagree")
        # As in _run_novae.py, search from the root toward the leaves and
        # count only active prototypes. Empty prototype branches do not add a domain.
        for row in reversed(levels):
            k = len(np.unique(row[active]))
            if k not in wanted:
                continue
            assigned = row[indices]
            domain_ids = assigned.astype(np.int64)
            if not np.array_equal(assigned, domain_ids):
                raise ValueError("Noninteger domain in cached Novae hierarchy")
            labels = pd.Series(pd.NA, index=leaves.index, dtype="string", name="cluster")
            labels.loc[observed.index] = ["D" + str(i) for i in domain_ids]
            key = f"k_{k}_from_shared_hierarchy"
            run.partitions[key] = labels
            run.requested_ks[key] = k
            run.hierarchy_partitions[k] = labels
            wanted.remove(k)
            if not wanted:
                return
        raise ValueError(f"Cached Novae hierarchy lacks observed cuts for k={sorted(wanted)}")
    except Exception as exc:
        problems.append((signature, f"{shared}: {exc}"))


def _novae_runs(root):
    runs = {}
    problems = []
    for folder in sorted(root.glob("k_*")):
        cut = NOVAE_CUT.fullmatch(folder.name)
        if not cut or not folder.is_dir():
            continue
        k = int(cut.group(1))
        path = folder / "labels.csv"
        signature = None
        try:
            metadata = _json(folder / "run_metadata.json")
            signature = _novae_signature(metadata)
            success = _json(folder / "_SUCCESS.json")
            if metadata.get("status") != "complete":
                raise ValueError(f"Novae cut status is {metadata.get('status')!r}")
            if int(metadata["requested_k"]) != k:
                raise ValueError("Directory and metadata disagree on requested k")
            if success.get("inference_signature", signature) != signature:
                raise ValueError("Novae cut metadata and success marker identify different fits")
            if int(success.get("requested_k", k)) != k:
                raise ValueError("Novae cut metadata and success marker identify different cuts")
            values = pd.read_csv(path, dtype=str, keep_default_na=False,
                                 usecols=["cell_id", "cluster"]).set_index("cell_id")["cluster"]
            _check_cell_ids(values.index, path)
            labels = _label_series(values)
        except Exception as exc:
            problems.append((signature, f"{folder}: {exc}"))
            continue
        run = _novae_fit(runs, signature, root)
        run.partitions[folder.name] = labels
        run.requested_ks[folder.name] = k
        if 2 <= k <= 5:
            run.hierarchy_partitions[k] = labels
    _add_novae_cache(root, runs, problems)
    for signature, message in problems:
        if signature is None and len(runs) == 1:
            run = next(iter(runs.values()))
        else:
            run = _novae_fit(runs, signature, root)
        run.issues.append(message)
    if None in runs:
        runs[None].hierarchy_error = "Novae hierarchy needs a common, nonempty inference_signature"
    yield from runs.values()


def iter_tree_runs(method, dataset_dir):
    """Yield runs with cell-ID-indexed partitions. Errors remain attached to their own run."""
    root = Path(dataset_dir)
    if method == "ctmap":
        for folder in _ctmap_folders(root):
            yield _read_ctmap(folder, root)
    elif method == "novae":
        yield from _novae_runs(root)
    else:
        raise ValueError(f"Unknown hierarchical benchmark method {method!r}")
