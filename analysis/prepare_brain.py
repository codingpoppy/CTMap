"""Prepare one shared section for CTMap, the comparison methods and scoring."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def prepare(section):
    """Apply the common cell filter and the two broad division recodes."""
    required = {"supertype", "parcellation_category", "parcellation_division"}
    missing = required.difference(section.obs)
    if missing:
        raise ValueError(f"Missing annotations: {sorted(missing)}")
    ids = section.obs_names
    if ids.has_duplicates or (ids.str.strip() == "").any():
        raise ValueError("Observation IDs must be unique and nonempty.")
    if "cell_id" in section.obs and not np.array_equal(section.obs.cell_id.astype(str), ids):
        raise ValueError("cell_id must agree with the observation index.")
    xy = np.asarray(section.obsm["spatial"])
    if xy.shape != (len(ids), 2):
        raise ValueError("Expected two spatial coordinates per observation.")
    division = section.obs["parcellation_division"].astype("string")
    keep = ~division.str.contains("unassigned", case=False, na=False).to_numpy(dtype=bool)
    keep &= section.obs["supertype"].notna().to_numpy() & np.isfinite(xy).all(axis=1)
    if not keep.any():
        raise ValueError("No usable cells in the section.")
    result = section[keep].copy()
    broad = result.obs["parcellation_division"].astype(object).copy()
    categories = result.obs["parcellation_category"]
    for name in ("fiber tracts", "VS"):
        broad.loc[categories.eq(name)] = name
    result.obs["parcellation_division"] = broad.astype("category")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Annotated sagittal section in H5AD format")
    parser.add_argument("--output", type=Path, default=Path("data/brain.h5ad"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    import anndata as ad

    source = ad.read_h5ad(args.input)
    result = prepare(source)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        staged = Path(folder) / "prepared.h5ad"
        result.write_h5ad(staged)
        os.link(staged, args.output)
    print(f"Retained {result.n_obs:,} of {source.n_obs:,} cells in {args.output}.")


if __name__ == "__main__":
    main()
