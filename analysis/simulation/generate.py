"""Generate one 5,000-cell section with spatial coordinates, cell types and reference labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS = ["Core", "Upper zone", "Middle zone", "Lower zone", "Outer layer"]
COUNTS = np.array([500, 260, 885, 2295, 1060])
CORE = (0.0, 0.30, 0.16, 0.24)
OUTER = (0.0, 0.50, 0.24, 0.50)
CUTS = np.array([0.12, 0.35, 0.84])
# Keep the two inactive columns and the sampling order of the seven-class design.
TYPES = np.array(
    ["cell type B", "cell type D", "", "cell type C", "cell type E", "", "cell type A"]
)
WEIGHTS = np.array(
    [
        [0.143, 0.002, 0, 0.481, 0.373, 0, 0.001],
        [0.020, 0.482, 0, 0.001, 0.424, 0, 0.073],
        [0.467, 0.482, 0, 0.049, 0.001, 0, 0.001],
        [0.078, 0.481, 0, 0.230, 0.001, 0, 0.210],
        [0.001, 0.001, 0, 0.001, 0.307, 0, 0.690],
    ]
)


def inside(u, v, ellipse):
    cu, cv, a, b = ellipse
    return ((u - cu) / a) ** 2 + ((v - cv) / b) ** 2 <= 1.0 + 1e-12


def sample_region(region, count, rng):
    """Draw points uniformly within the core or a non-core band."""
    if region == 0:
        cu, cv, a, b = CORE
        angles = rng.uniform(0, 2 * np.pi, count)
        radii = np.sqrt(rng.random(count))
        return np.column_stack(
            (cu + a * radii * np.cos(angles), cv + b * radii * np.sin(angles))
        )

    cu, cv, a, b = OUTER
    edges = np.concatenate(([cv - b], CUTS, [cv + b]))
    lo, hi = edges[region - 1 : region + 1]
    points = np.empty((count, 2))
    filled = 0
    while filled < count:
        # Batch size affects the random stream for all subsequent regions.
        size = min(250_000, max(1024, 4 * (count - filled)))
        u = rng.uniform(cu - a, cu + a, size)
        v = rng.uniform(lo, hi, size)
        band_v = v.copy()
        for cut in CUTS:
            band_v[np.isclose(v, cut, rtol=0, atol=1e-12)] = cut
        keep = np.searchsorted(CUTS, band_v, side="right") == region - 1
        keep &= inside(u, v, OUTER) & ~inside(u, v, CORE)
        accepted = np.column_stack((u[keep], v[keep]))[: count - filled]
        points[filled : filled + len(accepted)] = accepted
        filled += len(accepted)
    return points


def reference_labels(region_ids, probabilities):
    """Pool expected counts, retaining the original leaf order in each name."""
    from ctmap import custom_js_linkage

    tree = custom_js_linkage(COUNTS[:, None] * probabilities, return_distance_matrix=False)
    active = {i: [i] for i in range(len(REGIONS))}
    labels = {"GT_k5": np.asarray(REGIONS)[region_ids]}
    for step, (i, j, _, _) in enumerate(tree[:-1]):
        active[len(REGIONS) + step] = sorted(active.pop(int(i)) + active.pop(int(j)))
        names = [""] * len(REGIONS)
        for members in active.values():
            name = " + ".join(REGIONS[index] for index in members)
            for member in members:
                names[member] = name
        labels[f"GT_k{len(active)}"] = np.asarray(names)[region_ids]
    return {key: labels[key] for key in sorted(labels)}


def sample_design(seed):
    """Sample positions and cell types with separate, deterministic random streams."""
    rng = np.random.default_rng(seed)
    uv = np.vstack([sample_region(i, n, rng) for i, n in enumerate(COUNTS)])
    order = rng.permutation(len(uv))
    region_ids = np.repeat(np.arange(len(REGIONS)), COUNTS)[order]
    u, v = uv[order].T
    x = u + (0.014 * np.sin(2 * np.pi * v) + 0.006 * np.sin(5 * np.pi * v + 0.4))
    y = v + (
        0.012 * np.sin(2 * np.pi * x / 0.48 + 0.7)
        + 0.006 * np.sin(4 * np.pi * x / 0.48 - 0.5)
    )

    probabilities = WEIGHTS / WEIGHTS.max(axis=1, keepdims=True)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    type_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[0])
    codes = np.empty(len(uv), dtype=int)
    for i, p in enumerate(probabilities):
        rows = np.flatnonzero(region_ids == i)
        codes[rows] = type_rng.choice(len(p), size=len(rows), p=p)
    return uv[order], x, y, region_ids, codes, probabilities


def generate(seed):
    """Return the small spatial tutorial table, including evaluation labels."""
    uv, x, y, region_ids, codes, probabilities = sample_design(seed)
    return pd.DataFrame(
        {
            "cell_id": [f"cell_{i:07d}" for i in range(len(uv))],
            "x": x,
            "y": y,
            "cell_type": TYPES[codes],
            **reference_labels(region_ids, probabilities),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=153)
    parser.add_argument("--output", type=Path, required=True, help="New CSV file")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed.")
    if args.output.exists():
        parser.error("Choose a new output path.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    generate(args.seed).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
