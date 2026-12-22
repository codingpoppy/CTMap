"""Run the CTMap study settings on one section. Input files are read only."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from importlib.metadata import version
import platform
import numpy as np
import pandas as pd
import ctmap
from cleanup import clean_cut


DEFAULT_COMPONENTS = {"simulation": 5, "ileum": 25, "brain": 120}


def column(obs, key):
    """Read a standard H5AD categorical or dense annotation vector."""
    item = obs[key]
    if hasattr(item, "keys"):
        if "categories" not in item or "codes" not in item:
            raise ValueError(f"Unsupported H5AD encoding for {key}")
        categories = item["categories"]
        categories = categories.asstr()[:] if categories.dtype.kind in "SO" else categories[:]
        return pd.Categorical.from_codes(item["codes"][:], categories)
    return item.asstr()[:] if item.dtype.kind in "SO" else item[:]


def load_section(path, study):
    import h5py

    kind = "supertype" if study == "brain" else "cell_type"
    spatial = "spatial_yflipped" if study == "ileum" else "spatial"
    with h5py.File(path, "r") as file:
        obs = file["obs"]
        ids = pd.Index(column(obs, obs.attrs["_index"]), name="cell_id")
        types = pd.Series(column(obs, kind), index=ids)
        xy = pd.DataFrame(file["obsm"][spatial][:], index=ids)
        keep = types.notna().to_numpy() & np.isfinite(xy.to_numpy()).all(axis=1)
        if study == "brain" and "parcellation_division" in obs:
            division = pd.Series(column(obs, "parcellation_division")).astype(str)
            keep &= ~division.str.contains("unassigned", case=False, na=False).to_numpy()
        types = types.loc[keep].astype("category").cat.remove_unused_categories()
        return xy.loc[keep], types


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=list(DEFAULT_COMPONENTS))
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    sizes = p.add_mutually_exclusive_group()
    sizes.add_argument(
        "--candidate-k",
        type=int,
        nargs="+",
        help="Screen and refit one of these initial component counts",
    )
    sizes.add_argument(
        "--components", type=int, help="Override the initial component count for this study"
    )
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument(
        "--include-self",
        action="store_true",
        help="Include the focal cell in the neighborhood size",
    )
    p.add_argument(
        "--light-h5ad", action="store_true", help="Export a lightweight annotated H5AD"
    )
    p.add_argument("--neighbors", type=int, help="Overrides the neighborhood heuristic")
    p.add_argument(
        "--regularization",
        choices=["hill_floor", "entropy", "entropy_floor", "none"],
        default="hill_floor",
        help="Composition regularization (study default: hill_floor)",
    )
    p.add_argument(
        "--entropy-floor", type=float, help="Normalized Shannon floor (default: 0.30)"
    )
    p.add_argument(
        "--clean",
        type=int,
        nargs="+",
        default=[],
        help="Export separate cleaned assignments for these domain counts",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Output directory already exists. Choose a new path.")
    if args.entropy_floor is not None:
        if args.regularization != "entropy_floor":
            p.error("--entropy-floor requires --regularization entropy_floor")
        if not 0 <= args.entropy_floor <= 1:
            p.error("--entropy-floor must be between 0 and 1")
    K = DEFAULT_COMPONENTS[args.study] if args.components is None else args.components
    xy, types = load_section(args.input, args.study)
    settings = dict(
        n_components=K,
        seed=args.seed,
        n_neighbors=args.neighbors,
        include_self=args.include_self,
        regularization=args.regularization,
        beta=0.01,
        pilot_iter=100,
        max_iter=1000,
        m_step_iter=300,
    )
    if args.regularization == "hill_floor":
        settings["hill_floor"] = 1.5
    elif args.regularization == "entropy_floor":
        settings["entropy_floor"] = 0.30 if args.entropy_floor is None else args.entropy_floor
    screening = None
    if args.candidate_k:
        settings.pop("n_components")
        screening = ctmap.select_k(xy, types, candidates=args.candidate_k, **settings)
        out = screening.result
        settings.update(candidate_k=args.candidate_k, n_components=screening.recommended_k)
    else:
        out = ctmap.fit(xy, types, **settings)
    leaf_count = len(out.leaf_counts)
    cuts = [out.cut(k) for k in range(1, leaf_count + 1)]
    raw = pd.concat(cuts, axis=1)
    report = ctmap.validate_hierarchy_columns(raw, "", leaf_count)
    if args.clean:
        y = ctmap.neighborhood_counts(
            xy, types, n_neighbors=out.n_neighbors, include_self=args.include_self
        )
        for k in sorted(set(args.clean)):
            cuts.append(clean_cut(out, y, xy, k))
    settings.update(
        study=args.study,
        input=args.input.name,
        chosen_f=out.n_neighbors,
        alpha=out.alpha,
        occupied_domains=leaf_count,
        cell_count=len(types),
        iterations=len(out.log_likelihood),
        cleanup_levels=args.clean,
        python=platform.python_version(),
        versions={
            x: version(x)
            for x in [
                "ctmap",
                "numpy",
                "pandas",
                "scikit-learn",
                "jax",
                "jaxlib",
                "optax",
                "scipy",
                "h5py",
            ]
        },
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    labels = pd.concat([out.leaf, *cuts], axis=1)
    labels.to_csv(args.out / "domains.csv")
    report.to_csv(args.out / "hierarchy_validation.csv", index=False)
    np.savetxt(args.out / "leaf_distances.csv", out.distance_matrix, delimiter=",")
    if screening is not None:
        screening.summary.to_csv(args.out / "k_summary.csv", index=False)
        (args.out / "k_selection.json").write_text(
            json.dumps(screening.decision, indent=2, allow_nan=False) + "\n"
        )
    if args.light_h5ad:
        light = ctmap.make_ctmap_light_adata(types.rename("CTMap_cell_type").to_frame(), xy)
        extra = labels.filter(regex="_clean$") if args.clean else None
        labeled = ctmap.annotate_adata(
            light, out, cuts=range(1, leaf_count + 1), extra_labels=extra
        )
        ctmap.write_h5ad(labeled, args.out / "ctmap_light.h5ad")
    out.leaf_counts.to_csv(args.out / "leaf_counts.csv")
    out.profiles.to_csv(args.out / "neighborhood_profiles.csv", index_label="component")
    pd.DataFrame(out.linkage, columns=["left", "right", "height", "leaves"]).to_csv(
        args.out / "tree.csv", index=False
    )
    if out.selection is not None:
        out.selection.to_csv(args.out / "neighborhoods.csv", index=False)
    print(f"Saved {leaf_count} occupied domains and all raw cuts to {args.out}")


if __name__ == "__main__":
    main()
