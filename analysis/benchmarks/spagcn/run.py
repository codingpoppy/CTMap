"""Run spaGCN on one simulated tissue or the prepared brain section."""

import argparse
import re
from pathlib import Path

import run_spagcn_grid as grid
from spagcn_target_search import resolve_target_search

CONFIGS = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["simulation", "brain"])
    parser.add_argument("--seed", type=int, help="Simulation dataset seed (default 153)")
    parser.add_argument("--input", type=Path, help="Override the input H5AD path")
    parser.add_argument("--config", type=Path, help="Override the method YAML")
    parser.add_argument("--output-root", type=Path, help="Defaults to results/benchmark")
    parser.add_argument("--no-resume", action="store_true", help="Refit completed runs")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show the plan without reading data"
    )
    parser.add_argument(
        "--target-k",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="Optional extra resolutions for missing domain counts in simulations",
    )
    args = parser.parse_args()
    if args.study == "simulation":
        seed = args.seed
        if args.input is not None:
            match = re.search(r"_seed_z?(\d+)$", args.input.stem)
            if match:
                if seed is not None and int(match.group(1)) != seed:
                    parser.error("--seed does not match the input filename")
                seed = int(match.group(1))
        if seed is None:
            seed = 153
        if seed < 0:
            parser.error("--seed must be nonnegative")
        dataset_id = f"sim_hierarchical_sc3_new_v2_2.0_seed_{seed}"
        source = Path("data/simulation") / (dataset_id + ".h5ad")
    else:
        if args.seed is not None or args.target_k is not None:
            parser.error("--seed and --target-k apply only to simulations")
        dataset_id = "zhuang_abca_3"
        source = Path("data/brain.h5ad")
    source = (args.input or source).expanduser().resolve()
    if not args.dry_run and not source.is_file():
        parser.error(f"Missing input file {source}")
    config = args.config or CONFIGS / args.study / "spagcn.yaml"

    raw, _ = grid.load_yaml(config)
    if args.output_root is not None:
        raw["output_root"] = str(args.output_root)
    method = grid.validate_method_config(raw)
    dataset = {"id": dataset_id, "path": source, "spatial_key": "spatial"}
    if args.study == "brain":
        dataset["cell_filter"] = {
            "key": "parcellation_division",
            "exclude_contains": ["unassigned"],
            "case_sensitive": True,
        }
        dataset["ground_truth"] = {
            "key": "parcellation_division",
            "collapse_from": {
                "key": "parcellation_category",
                "mapping": {"fiber tracts": "fiber tracts", "VS": "VS"},
            },
        }
    output = grid.dataset_output_directory(method["output_root"], dataset_id)
    resolutions = method["resolution_values"]
    count = sum(1 for _ in grid.planned_runs(dataset, method))
    search = resolve_target_search(method.get("target_search"), resolutions, args.target_k)

    print(f"Dataset: {dataset_id}\nInput: {source}\nOutput: {output}")
    print(
        f"Initial grid: {count} fits at {len(resolutions)} resolutions "
        f"({min(resolutions):g} to {max(resolutions):g})"
    )
    if search:
        print(f"Optional target counts: {search['targets']}")
    if args.dry_run:
        return 0

    if search:
        from run_spagcn_grid_batch import run_dataset

        failures = run_dataset(dataset, method, search, resume=not args.no_resume)
    else:
        failures = grid.run_dataset(
            dataset, method, resume=not args.no_resume, continue_on_error=True
        )

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
