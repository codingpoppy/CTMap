"""Dynamic cuts of fitted hierarchies, including previously saved CTMap outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
from .hierarchy import dynamic_tree_cut, jensen_shannon_divergence


def _distances(counts):
    """Recover the leaf divergences when an older export lacks the matrix."""
    out = np.zeros((len(counts), len(counts)))
    for i in range(len(counts)):
        for j in range(i):
            out[i, j] = out[j, i] = jensen_shannon_divergence(counts[i], counts[j])
    return out


def assign_dynamic(linkage, distances, counts, leaves, **options):
    """Map the final branch assignments to cells using the original leaf order."""
    if not counts.index.is_unique or counts.index.hasnans:
        raise ValueError("Leaf identifiers must be unique and complete")
    if not leaves.index.is_unique or leaves.index.hasnans or leaves.isna().any():
        raise ValueError("Cell identifiers must be unique and all assignments complete")
    indices = counts.index.get_indexer(leaves)
    if (indices < 0).any():
        raise ValueError("Some cell assignments reference unknown leaves")
    mass = counts.to_numpy(dtype=float)
    if not np.array_equal(np.bincount(indices, minlength=len(counts)), mass.sum(axis=1)):
        raise ValueError("The focal cell counts do not match the assigned cells per leaf")
    if distances is None:
        distances = _distances(mass)
    details = dynamic_tree_cut(
        linkage, distances, mass, leaf_labels=counts.index.tolist(), **options
    )
    final = details["final_labels"]
    if np.any(final <= 0):
        raise RuntimeError("Unresolved labels remain after the dynamic cut")
    k = int(np.unique(final).size)
    details["n_domains"] = k
    details["cell_labels"] = pd.Series(
        final[indices], index=leaves.index, name=f"dynamic_k{k}"
    )
    details["leaf_table"] = pd.DataFrame(
        {
            "core_label": details["core_labels"],
            "small_label": details["small_labels"],
            "dynamic_label": final,
        },
        index=counts.index.rename("leaf"),
    )
    return details


def cut_saved_tree(directory, **options):
    """Perform a post hoc cut on one complete CTMap output directory.

    Accepts the study CSVs or original pipeline CSVs. The fit and dendrogram
    are read as saved. If distances are missing, recompute only the initial
    pairwise Jensen–Shannon divergences from the ordered leaf counts.
    Returns cell_labels, leaf_table, n_domains and dynamic_tree_cut diagnostics.
    """
    path = Path(directory)
    layouts = [
        ("tree.csv", "leaf_counts.csv", "domains.csv", "leaf", "leaf_distances.csv"),
        (
            "tree_linkage_jsd.csv",
            "leaf_by_hierarchy_cell_type_counts.csv",
            "obs_labels.csv",
            "CTMap_leaf",
            "tree_distance_jsd.csv",
        ),
    ]
    matches = [
        layout for layout in layouts if all((path / name).is_file() for name in layout[:3])
    ]
    if len(matches) != 1:
        raise ValueError("Supply one complete study or original pipeline output directory")
    tree_file, count_file, cell_file, leaf_col, distance_file = matches[0]
    if tree_file == "tree.csv":
        linkage = pd.read_csv(path / tree_file, float_precision="round_trip")[
            ["left", "right", "height", "leaves"]
        ].to_numpy(dtype=float)
    else:
        linkage = np.loadtxt(path / tree_file, delimiter=",", ndmin=2)
    table = pd.read_csv(path / count_file, dtype=str, keep_default_na=False)
    counts = table.iloc[:, 1:].astype(float)
    counts.index = pd.Index(table.iloc[:, 0].to_numpy(), name="leaf")
    cells = pd.read_csv(
        path / cell_file, dtype=str, keep_default_na=False, usecols=["cell_id", leaf_col]
    )
    leaves = cells.set_index("cell_id")[leaf_col]
    if any(
        ix.str.strip().eq("").any() for ix in (table.iloc[:, 0], cells["cell_id"], leaves)
    ):
        raise ValueError("Cell and leaf identifiers cannot be blank")
    if not (
        np.isfinite(counts.to_numpy()).all()
        and (counts.to_numpy() >= 0).all()
        and (counts.sum(axis=1) > 0).all()
    ):
        raise ValueError("Each leaf requires finite nonnegative counts and a positive total")
    distances = _distances(counts.to_numpy())
    if (path / distance_file).is_file():
        stored = np.loadtxt(path / distance_file, delimiter=",", ndmin=2)
        if stored.shape != distances.shape or not np.allclose(
            stored, distances, rtol=1e-7, atol=1e-10
        ):
            raise ValueError("Saved distances do not match the ordered leaf profiles")
        distances = stored
    return assign_dynamic(linkage, distances, counts, leaves, **options)
