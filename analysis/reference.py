"""Build the expected-count simulation tree and export separate reference labels."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import ctmap
from study import column

N_REGIONS = 5


def design_labels(obs, probabilities, counts, custom_js_linkage):
    """Cut the design linkage after each successive merge, even with tied heights."""
    obs = obs.loc[:, ["region_id", "region_name"]].copy()
    if obs.index.hasnans or obs.isna().any().any():
        raise ValueError("Cell IDs, region IDs and region names must be complete.")
    obs.index = obs.index.astype(str)
    if not obs.index.is_unique or (obs.index == "").any():
        raise ValueError("Cell IDs must be unique and nonempty.")
    obs["region_id"] = pd.to_numeric(obs["region_id"], errors="raise")
    obs["region_name"] = obs["region_name"].astype(str)
    regions = obs.drop_duplicates().sort_values("region_id")
    if not np.array_equal(regions["region_id"].to_numpy(), np.arange(N_REGIONS)):
        raise ValueError("Expected one region name per design row with region IDs 0..4.")
    if not regions["region_name"].is_unique or (regions["region_name"] == "").any():
        raise ValueError("Expected five distinct, nonempty region names.")
    probabilities = np.asarray(probabilities, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != N_REGIONS:
        raise ValueError("Expected five rows in region_cell_type_probabilities.")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Each row of region_cell_type_probabilities must sum to one.")
    if counts.shape != (N_REGIONS,) or not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Expected five positive region_counts in design row order.")

    # Same expected-count linkage used by ctmap_rf_distance, independent of expression.
    result = custom_js_linkage(counts[:, None] * probabilities, adjust_height=True)
    linkage = result[0] if isinstance(result, tuple) else result
    if np.shape(linkage) != (N_REGIONS - 1, 4):
        raise ValueError("Expected a five-leaf binary linkage from the design.")

    names = regions["region_name"].tolist()
    active = {i: [i] for i in range(N_REGIONS)}
    out = pd.DataFrame({"GT_k5": obs["region_name"]}, index=obs.index)
    out.index.name = "cell_id"
    for step, (left, right, _, _) in enumerate(linkage[:-1]):
        members = sorted(active.pop(int(left)) + active.pop(int(right)))
        active[N_REGIONS + step] = members
        leaf_labels = {}
        for member_ids in active.values():
            name = " + ".join(names[i] for i in member_ids)
            leaf_labels.update(dict.fromkeys(member_ids, name))
        if len(set(leaf_labels.values())) != len(active):
            raise ValueError("Region names produce ambiguous merged group names.")
        out[f"GT_k{len(active)}"] = obs["region_id"].map(leaf_labels)
    return out


def read_reference(path):
    """Read simulation design arrays and return per-cell labels without changing the input."""
    import h5py

    with h5py.File(path, "r") as f:
        obs = f["obs"]
        frame = pd.DataFrame(
            {k: column(obs, k) for k in ["region_id", "region_name"]},
            index=column(obs, obs.attrs["_index"]),
        )
        design = f["uns/simulation"]
        return design_labels(
            frame,
            design["region_cell_type_probabilities"][:],
            design["region_counts"][:],
            ctmap.custom_js_linkage,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = read_reference(args.input)
    result.to_csv(args.output, mode="x")


if __name__ == "__main__":
    main()
