"""Apply a dynamic cut to an already saved CTMap tree. Never refit the model."""

import argparse
import json
from pathlib import Path
from importlib.metadata import version

import ctmap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_dir", type=Path, help="Existing directory of fit CSVs")
    p.add_argument("out", type=Path, help="A new, separate output directory")
    p.add_argument(
        "--min-cluster-size", type=int, default=2, help="Minimum leaves per core group"
    )
    p.add_argument("--deep-split", type=int, choices=range(5), default=2)
    p.add_argument("--cut-height", type=float)
    threshold = p.add_mutually_exclusive_group()
    threshold.add_argument("--radius-multiplier", type=float, default=1.1)
    threshold.add_argument("--no-threshold", action="store_true")
    p.add_argument(
        "--above-threshold-action", choices=["new_group", "assign_local"], default="new_group"
    )
    p.add_argument("--split-small-branches", action="store_true")
    p.add_argument(
        "--expect-k",
        type=int,
        help="Check the observed count after cutting. Does not affect the cut.",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory")
    if args.expect_k is not None and args.expect_k < 1:
        p.error("--expect-k must be positive")
    result = ctmap.cut_saved_tree(
        args.fit_dir,
        min_cluster_size=args.min_cluster_size,
        deep_split=args.deep_split,
        cut_height=args.cut_height,
        alpha=None if args.no_threshold else args.radius_multiplier,
        above_threshold_action=args.above_threshold_action,
        respect_small_clusters=not args.split_small_branches,
    )
    k = result["n_domains"]
    report = {
        key: result[key]
        for key in [
            "n_domains",
            "parameters",
            "group_radii",
            "global_mean_radius",
            "jsd_threshold",
            "assignment_details",
        ]
    }
    report.update(
        expected_k=args.expect_k,
        count_matches=(None if args.expect_k is None else k == args.expect_k),
        dynamic_tree_cut_version=version("dynamicTreeCut"),
        source_directory=args.fit_dir.name,
    )
    body = json.dumps(report, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=False)
    result["cell_labels"].to_csv(args.out / "dynamic_domains.csv", index_label="cell_id")
    result["leaf_table"].to_csv(args.out / "dynamic_leaves.csv")
    (args.out / "dynamic_settings.json").write_text(body + "\n")
    print(f"Dynamic cut produced {k} domains. Results saved to {args.out}")
    if args.expect_k is not None and k != args.expect_k:
        p.error(
            f"Expected {args.expect_k} domains but observed {k}. Saved the observed result unchanged."
        )


if __name__ == "__main__":
    main()
