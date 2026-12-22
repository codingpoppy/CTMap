"""Score each submitted partition once. Each CSV must have one row per cell."""

import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score, v_measure_score


def load(path):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "cell_id" not in data or len(data) == 0:
        raise ValueError(f"{path} must contain cell_id and at least one row")
    if data.cell_id.str.strip().eq("").any() or data.cell_id.duplicated().any():
        raise ValueError(f"{path} contains empty or repeated cell IDs")
    return data.set_index("cell_id")


def score(predicted, reference, columns, fixed_reference=None):
    if not predicted.index.sort_values().equals(reference.index.sort_values()):
        raise ValueError("Cell ID sets must agree. Resolve any filtering before scoring.")
    reference = reference.loc[predicted.index]
    for name in columns:
        labels = predicted[name]
        k = labels.nunique()
        ref = fixed_reference or f"GT_k{k}"
        if ref not in reference:
            raise ValueError(f"Missing {ref} for {name} with {k} distinct labels")
        y = reference[ref]
        if labels.str.strip().eq("").any() or y.str.strip().eq("").any():
            raise ValueError(f"Empty labels in {name} or {ref}")
        yield dict(
            partition=name,
            reference=ref,
            n_cells=len(y),
            realized_k=k,
            AMI=adjusted_mutual_info_score(y, labels),
            V_measure=v_measure_score(y, labels),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predicted", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--columns", nargs="+", required=True)
    parser.add_argument("--reference-column", help="One fixed annotation for all partitions")
    args = parser.parse_args()
    if len(set(args.columns)) != len(args.columns):
        parser.error("Supply each prediction column once")
    rows = score(
        load(args.predicted), load(args.reference), args.columns, args.reference_column
    )
    pd.DataFrame(rows).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
