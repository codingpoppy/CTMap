#!/usr/bin/env python3
"""Export GT_k5 through GT_k2 as a separate compressed CSV per simulated section."""

import argparse
from pathlib import Path
import re
import sys

PROJECT = Path(".")
DATASET = "sim_hierarchical_sc3_new_v2_2.0"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--dataset", default=DATASET, help="Filename prefix before _seed_<integer>.h5ad")
    parser.add_argument("--data-dir", type=Path, help="Default: PROJECT/results/simulation/DATASET")
    parser.add_argument("--truth-root", type=Path, help="Default: DATA_DIR/ground_truth")
    parser.add_argument("--start-seed", "--seed-start", "--seed_start", type=int,
                        help="First seed to include (inclusive)")
    parser.add_argument("--end-seed", "--seed-end", "--seed_end", type=int,
                        help="Last seed to include (inclusive)")
    args = parser.parse_args(argv)
    if args.start_seed is not None and args.end_seed is not None and args.start_seed > args.end_seed:
        parser.error("--start-seed must be <= --end-seed.")
    project = args.project_dir.expanduser()
    data_dir = (args.data_dir or project / "results" / "simulation" / args.dataset).expanduser()
    truth_root = (args.truth_root or data_dir / "ground_truth").expanduser()
    if not data_dir.is_dir():
        parser.error(f"Data directory does not exist: {data_dir}")
    pattern = re.compile(re.escape(args.dataset) + r"_seed_(\d+)\.h5ad")
    datasets = []
    for path in data_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            seed = int(match[1])
            if ((args.start_seed is None or seed >= args.start_seed)
                    and (args.end_seed is None or seed <= args.end_seed)):
                datasets.append((seed, path))
    if not datasets:
        parser.error(f"No matching {args.dataset}_seed_*.h5ad files under {data_dir} in the seed range.")

    # Both entry points use the same read-only expected-count calculation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from reference import read_reference

    failures = 0
    for seed, path in sorted(datasets):
        destination = truth_root / path.stem / "ground_truth.csv.gz"
        try:
            labels = read_reference(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            labels.to_csv(destination, compression="gzip", mode="x")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            print(f"[seed {seed}] Failed for {path}: {exc}", file=sys.stderr, flush=True)
            failures += 1
            continue
        print(f"[seed {seed}] {len(labels)} cells -> {destination}", flush=True)
    print(f"Generated ground truth for {len(datasets) - failures}/{len(datasets)} input files.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
