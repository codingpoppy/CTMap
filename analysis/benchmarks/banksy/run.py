"""Run BANKSY on one simulated tissue or the prepared brain section."""

import argparse
import re
from pathlib import Path

import run_banksy_grid as grid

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
    config = args.config or CONFIGS / args.study / "banksy.yaml"

    settings = grid.resolve_settings(grid.load_yaml(config), args.target_k)
    if args.output_root is not None:
        settings["output_root"] = str(args.output_root)
    dataset = {"id": dataset_id, "adata": str(source), "spatial_key": "spatial"}
    output = Path(settings["output_root"]).expanduser().resolve() / "banksy" / dataset_id
    resolutions = settings["resolutions"]
    count = len(settings["max_ms"]) * sum(1 for _ in grid.requested_tasks(settings))
    search = settings.get("target_search")
    print(f"Spatial weights: {settings['lambdas']}")

    print(f"Dataset: {dataset_id}\nInput: {source}\nOutput: {output}")
    print(
        f"Initial grid: {count} fits at {len(resolutions)} resolutions "
        f"({min(resolutions):g} to {max(resolutions):g})"
    )
    if search:
        print(f"Optional target counts: {search['targets']}")
    if args.dry_run:
        return 0

    failures = grid.run_dataset(
        dataset,
        settings,
        resume=settings["resume"] and not args.no_resume,
        force=args.no_resume,
    )

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
