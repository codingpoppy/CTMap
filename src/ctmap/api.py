"""Fit a composition model and use the same tree at multiple resolutions."""

from __future__ import annotations
from dataclasses import dataclass
from numbers import Real
from typing import Optional
import numpy as np
import pandas as pd
from .core import fit_mixture
from .hierarchy import cut_tree, custom_js_linkage
from .neighborhood import integer, aligned_types, neighborhood_counts, suggest_neighbors


@dataclass
class Result:
    """One model fit. The order of the rows in leaf_counts defines linkage leaf order."""

    leaf: pd.Series
    profiles: pd.DataFrame
    memberships: pd.DataFrame
    leaf_counts: pd.DataFrame
    linkage: np.ndarray
    alpha: float
    log_likelihood: np.ndarray
    n_neighbors: Optional[int] = None
    selection: Optional[pd.DataFrame] = None
    regularization: str = "hill_floor"
    hill_floor: Optional[float] = None
    entropy_floor: Optional[float] = None
    include_self: bool = False
    distance_matrix: Optional[np.ndarray] = None

    def dynamic_cut(self, *, return_details=False, **options):
        """Cut a finished tree adaptively. The number of groups is an output.

        By default return a cell-indexed Series. With return_details=True return
        a dictionary containing cell_labels and the dynamic_tree_cut diagnostics.
        The optional alpha here scales the post hoc divergence threshold only.
        """
        from .posthoc import assign_dynamic

        details = assign_dynamic(
            self.linkage, self.distance_matrix, self.leaf_counts, self.leaf, **options
        )
        return details if return_details else details["cell_labels"]

    def cut(self, k):
        """Return one-based labels, following the reverse order of merges."""
        ids = self.leaf_counts.index.get_indexer(self.leaf)
        return pd.Series(cut_tree(self.linkage, ids, k), index=self.leaf.index, name=f"k{k}")


def _parameter(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _regularizer(regularization, hill_floor, entropy_floor, n_types):
    """Return the canonical name and the threshold used by the selected mode."""
    if regularization is None:
        return "none", None
    aliases = {
        "shannon": "entropy",
        "shannon_floor": "entropy_floor",
        "simpson_floor": "hill_floor",
    }
    if isinstance(regularization, str):
        name = regularization.lower()
        name = aliases.get(name, name)
        if name == "hill_floor":
            floor = _parameter(hill_floor, "hill_floor")
            if not 1 < floor <= n_types:
                raise ValueError("hill_floor must be above 1 and at most the number of types")
            return name, floor
        if name == "entropy_floor":
            floor = _parameter(entropy_floor, "entropy_floor")
            if floor > 1:
                raise ValueError("entropy_floor must be between 0 and 1")
            return name, floor
        if name in ("entropy", "none"):
            return name, None
    raise ValueError("regularization must be hill_floor, entropy, entropy_floor or none")


def fit_counts(
    counts,
    cell_types,
    *,
    n_components,
    seed=12345,
    regularization="hill_floor",
    hill_floor=1.5,
    entropy_floor=0.30,
    beta=0.01,
    alpha=None,
    pilot_iter=100,
    max_iter=1000,
    m_step_iter=300,
):
    """Fit a cells-by-types matrix of integer counts, then aggregate assigned cells.

    Supply the focal cell labels in row order for hierarchy construction.
    n_components is the initial mixture size. beta multiplies the median positive
    pilot count unless alpha is supplied directly. The three iteration limits
    apply to the pilot, main fit and inner optimizer, respectively.

    Select regularization="hill_floor" (default) for an inverse Simpson floor,
    "entropy" to reward Shannon entropy, "entropy_floor" for a floor on entropy
    divided by log(number of types), or "none" for unpenalized fitting.
    The Hill and normalized entropy thresholds default to 1.5 and 0.30.
    The result reports the canonical mode and any applicable threshold.
    """
    data = np.asarray(counts, dtype=float)
    if data.ndim != 2 or not all(data.shape):
        raise ValueError("counts must be a nonempty matrix")
    if (
        not np.isfinite(data).all()
        or (data < 0).any()
        or (data != np.floor(data)).any()
        or (data.sum(axis=1) <= 0).any()
    ):
        raise ValueError("Use nonnegative integer counts with positive row sums")
    n, m = data.shape
    columns = counts.columns if isinstance(counts, pd.DataFrame) else pd.RangeIndex(m)
    if not columns.is_unique or columns.hasnans:
        raise ValueError("Cell-type columns must be unique and nonmissing")
    labels = aligned_types(cell_types, counts)
    k = integer(n_components, "n_components")
    if k > n:
        raise ValueError("n_components cannot exceed the number of cells")
    seed = integer(seed, "seed", 0)
    if seed >= 2**32:
        raise ValueError("seed must be below 2**32")
    mode, floor = _regularizer(regularization, hill_floor, entropy_floor, m)
    theta, gamma, history, strength = fit_mixture(
        data,
        k,
        seed,
        _parameter(beta, "beta"),
        None if alpha is None else _parameter(alpha, "alpha"),
        floor,
        integer(pilot_iter, "pilot_iter"),
        integer(max_iter, "max_iter"),
        integer(m_step_iter, "m_step_iter"),
        regularization=mode,
    )
    leaf = pd.Series(gamma.argmax(axis=1), index=labels.index, name="leaf")
    occupied, inverse = np.unique(leaf.to_numpy(), return_inverse=True)
    empirical = np.zeros((len(occupied), len(labels.cat.categories)), dtype=np.int64)
    np.add.at(empirical, (inverse, labels.cat.codes.to_numpy()), 1)
    freq = pd.DataFrame(
        empirical, index=pd.Index(occupied, name="leaf"), columns=labels.cat.categories
    )
    tree, distances = custom_js_linkage(empirical)
    return Result(
        leaf,
        pd.DataFrame(theta, columns=columns),
        pd.DataFrame(gamma, index=leaf.index),
        freq,
        tree,
        strength,
        history,
        distance_matrix=distances,
        regularization=mode,
        hill_floor=floor if mode == "hill_floor" else None,
        entropy_floor=floor if mode == "entropy_floor" else None,
    )


def fit(
    coordinates,
    cell_types,
    *,
    n_components,
    n_neighbors=None,
    include_self=False,
    neighborhood_options=None,
    **options,
):
    """Fit one section. Omit n_neighbors to choose the neighborhood size automatically.

    Accepts an N by d coordinate matrix and N categorical annotations in row order.
    Set include_self=True to count the focal cell once within the total size.
    neighborhood_options is a dictionary of thresholds or candidate sizes for
    suggest_neighbors and applies when n_neighbors is omitted.
    Pass regularization="entropy" or "entropy_floor" for Shannon regularization.
    By default, use the Hill floor. All model options go to fit_counts.
    """
    selection = None
    if n_neighbors is None:
        n_neighbors, selection = suggest_neighbors(
            coordinates, cell_types, include_self=include_self, **(neighborhood_options or {})
        )
    elif neighborhood_options:
        raise ValueError("Choose a fixed n_neighbors or supply neighborhood_options")
    data = neighborhood_counts(
        coordinates, cell_types, n_neighbors=n_neighbors, include_self=include_self
    )
    result = fit_counts(data, cell_types, n_components=n_components, **options)
    result.n_neighbors = int(n_neighbors)
    result.selection = selection
    result.include_self = bool(include_self)
    return result
