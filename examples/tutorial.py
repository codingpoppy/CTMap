"""Identify domains in seed 153, then compare four raw cuts with the design."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, v_measure_score
import ctmap


def spatial_maps(cells, labels, filename):
    palette = ["#BC4650", "#9B69AE", "#28679C", "#E59637", "#328361"]
    fig, axes = plt.subplots(1, 4, figsize=(9, 5), layout="constrained")
    for k, ax in zip([5, 4, 3, 2], axes):
        for domain, group in cells.groupby(labels[f"k{k}"]):
            ax.scatter(group.x, group.y, s=2.1, color=palette[int(domain) - 1], linewidths=0)
        ax.set_title(f"{k} domains", fontweight="bold", fontsize=12)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo_output"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory with --out")
    cells = pd.read_csv(
        Path(__file__).with_name("seed_153.csv"),
        index_col="cell_id",
        float_precision="round_trip",
    )
    # The only input features are cell positions and cell-type annotations.
    result = ctmap.fit(cells[["x", "y"]], cells.cell_type, n_components=5)
    print("Neighbors selected:", result.n_neighbors)
    print("Calibrated alpha:", result.alpha)
    labels = pd.concat([result.cut(k) for k in range(2, 6)], axis=1)
    # Reference labels enter only after fitting and cutting the tree.
    rows = []
    for k in range(2, 6):
        truth, pred = cells[f"GT_k{k}"], labels[f"k{k}"]
        rows.append(
            {
                "k": k,
                "AMI": adjusted_mutual_info_score(truth, pred),
                "V_measure": v_measure_score(truth, pred),
            }
        )
    scores = pd.DataFrame(rows)
    print(scores.round(4).to_string(index=False))
    print(pd.crosstab(cells.GT_k5, labels.k5))
    args.out.mkdir(parents=True, exist_ok=False)
    domains = pd.concat([result.leaf, result.cut(1), labels], axis=1)
    ctmap.validate_hierarchy_columns(domains, "", 5)
    domains.to_csv(args.out / "domains.csv")
    pd.DataFrame(result.linkage, columns=["left", "right", "height", "leaves"]).to_csv(
        args.out / "tree.csv", index=False
    )
    result.selection.to_csv(args.out / "neighborhoods.csv", index=False)
    result.leaf_counts.to_csv(args.out / "leaf_counts.csv")
    scores.to_csv(args.out / "agreement.csv", index=False)
    spatial_maps(cells, labels, args.out / "domains.png")


if __name__ == "__main__":
    main()
