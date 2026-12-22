"""Export cell annotations and positions for the Python 3.7 spatial-LDA fitter."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def dataset_arguments(parser):
    parser.add_argument("study", choices=("simulation", "brain"))
    parser.add_argument("--seed", type=int, help="Simulation dataset seed (default 153)")
    parser.add_argument("--input", type=Path, help="Original H5AD file")
    parser.add_argument(
        "--output-root", type=Path, help="Benchmark root (default results/benchmark)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing files"
    )


def plan(args):
    """Use the same input names in the preparation and fitting environments."""
    brain = args.study == "brain"
    if brain and args.seed is not None:
        raise ValueError("--seed identifies a simulation. Omit it for the brain.")
    seed = args.seed if args.seed is not None else 153
    if seed < 0:
        raise ValueError("Supply a nonnegative simulation seed.")
    dataset = "zhuang_abca_3" if brain else f"sim_hierarchical_sc3_new_v2_2.0_seed_{seed}"
    default = (
        Path("data/brain.h5ad") if brain else Path("data/simulation") / (dataset + ".h5ad")
    )
    source = (args.input or default).expanduser().resolve()
    config_path = Path(__file__).resolve().parents[1] / args.study / "spatial_lda.yaml"
    with config_path.open(encoding="utf-8") as handle:
        method = yaml.safe_load(handle)
    root = (args.output_root or Path(method["output_root"])).expanduser().resolve()
    method["output_root"] = str(root)
    output = root / "spatial_lda" / dataset
    inputs = output / "inputs"
    cfg = {
        "input_h5ad": str(source),
        "input_obs_csv": str(inputs / "obs.csv.gz"),
        "input_spatial_npy": str(inputs / "spatial.npy"),
        "cell_id_col": "cell_id",
        "spatial_key": "spatial",
        "cell_type_col": "supertype" if brain else "cell_type",
        "reference_col": "parcellation_division" if brain else "region_name",
    }
    if brain:
        cfg["keep_obs_columns"] = ["parcellation_category"]
        cfg["row_operations"] = {
            "exclude": [
                {"column": "parcellation_division", "contains": "unassigned", "case": False}
            ],
            "recode": [
                {
                    "target_column": "parcellation_division",
                    "when_column": "parcellation_category",
                    "equals": label,
                    "value": label,
                }
                for label in ("fiber tracts", "VS")
            ],
        }
    return dataset, source, output, method, cfg


def source_info(source):
    stat = source.stat()
    return {"path": str(source), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def export(source, output, cfg):
    import anndata as ad

    directory = output / "inputs"
    if directory.exists():
        raise FileExistsError(f"{directory} exists. Use a new --output-root to preserve it.")
    before = source_info(source)
    adata = ad.read_h5ad(source, backed="r")
    try:
        ids = pd.Index(adata.obs_names.astype(str))
        if ids.has_duplicates or (ids == "").any():
            raise ValueError("Expected unique, nonempty observation IDs.")
        if "cell_id" in adata.obs and not np.array_equal(
            adata.obs["cell_id"].astype(str), ids
        ):
            raise ValueError("The cell_id column conflicts with the H5AD observation IDs.")
        columns = [cfg["cell_type_col"], cfg["reference_col"]] + cfg.get(
            "keep_obs_columns", []
        )
        if "recommended_fs" in adata.obs:
            columns.append("recommended_fs")
        obs = adata.obs.loc[:, columns].copy()
        obs.insert(0, "cell_id", ids.to_numpy())
        coords = np.asarray(adata.obsm[cfg["spatial_key"]], dtype=float).copy()
    finally:
        adata.file.close()
    if coords.ndim != 2 or coords.shape[1] < 2 or len(coords) != len(obs):
        raise ValueError("Expected one row of spatial coordinates per cell.")
    if not np.isfinite(coords).all():
        raise ValueError("Coordinates must be finite.")
    if source_info(source) != before:
        raise RuntimeError("The H5AD changed during export.")
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        obs.to_csv(stage / "obs.csv.gz", index=False, compression="gzip")
        np.save(stage / "spatial.npy", coords, allow_pickle=False)
        (stage / "source.json").write_text(json.dumps(before, indent=2) + "\n")
        stage.rename(directory)
    print(f"Wrote {len(obs)} cells to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_arguments(parser)
    args = parser.parse_args()
    _, source, output, _, cfg = plan(args)
    print(f"{source} -> {output / 'inputs'}")
    if not args.dry_run:
        export(source, output, cfg)


if __name__ == "__main__":
    main()
