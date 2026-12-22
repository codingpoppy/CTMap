"""Generate one study section with simulated expression or spatial annotations alone."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from generate import CORE, OUTER, CUTS, COUNTS, REGIONS, TYPES, sample_design

MAPPING = Path(__file__).with_name("ileum_cell_types.csv")
PREFIX = "sim_hierarchical_sc3_new_v2_2.0"
CLASSES = np.array(
    [
        "Endothelial/Vascular",
        "Epithelial",
        "Glial",
        "Immune-Lymphoid",
        "Immune-Myeloid",
        "Neuronal",
        "Stromal/Mesenchymal",
    ]
)


def reference_pools(reference, mapping=MAPPING):
    """Align broad classes to the reference cells after exclusion of GALT."""
    table = pd.read_csv(mapping, dtype=str, keep_default_na=False)
    if (
        table.cell_type.duplicated().any()
        or table.cell_type.eq("").any()
        or not table.broad_class.isin(CLASSES).all()
    ):
        raise ValueError("The mapping needs unique cell types and known broad classes.")
    if not {"cell_type", "layer"}.issubset(reference.obs):
        raise ValueError("Reference obs must contain cell_type and layer.")
    source = reference[~reference.obs["layer"].isin(["GALT"])].copy()
    fine = source.obs["cell_type"].astype("string")
    broad = fine.map(table.set_index("cell_type")["broad_class"])
    if broad.isna().any():
        unknown = sorted(fine[broad.isna()].fillna("<missing>").unique())
        raise ValueError(f"Unmapped reference cell types: {unknown}")
    pools = [np.flatnonzero(broad.eq(name).to_numpy()) for name in CLASSES]
    return source, pools


def simulate(seed, reference=None, mapping=MAPPING):
    """Use the same geometry and categorical draws as the CSV tutorial."""
    import anndata as ad

    uv, x, y, region_ids, codes, probabilities = sample_design(seed)
    ids = pd.Index([f"cell_{i:07d}" for i in range(len(x))], name="cell_id")
    obs = pd.DataFrame(
        {
            "u": uv[:, 0],
            "v": uv[:, 1],
            "x": x,
            "y": y,
            "region_id": region_ids,
            "region_name": np.asarray(REGIONS)[region_ids],
            "cell_type": pd.Categorical(TYPES[codes]),
            "cell_type_biological": pd.Categorical.from_codes(codes, CLASSES),
        },
        index=ids,
    )
    metadata = dict(
        seed=int(seed),
        region_names=REGIONS,
        cell_type_annotations=CLASSES.tolist(),
        region_cell_type_probabilities=probabilities,
        region_counts=COUNTS,
        region_proportions=COUNTS / COUNTS.sum(),
        irregular=True,
        outer_ellipse=np.asarray(OUTER),
        core_ellipse=np.asarray(CORE),
        band_cuts=CUTS,
        band_region_ids=np.arange(1, 5),
        geometry="villus_template_v6",
        coordinate_units="arbitrary; y increases downward",
        expression_backend="none",
    )
    obsm = {"spatial": np.column_stack((x, y))}
    if reference is None:
        return ad.AnnData(obs=obs, obsm=obsm, uns={"simulation": metadata})

    from expression import sample_expression

    source, pools = reference_pools(reference, mapping)
    if source.X is None or not source.n_vars:
        raise ValueError("Expected nonnegative, unlogged expression in reference.X.")
    # Reserve all seven streams, even for the two classes with zero probability.
    counts, model = sample_expression(
        source.X,
        pools,
        CLASSES,
        codes,
        ids,
        librarysize=10_000,
        noise_scale=2.0,
        reference_mode="pseudocounts",
        count_mode="native",
        n_cores=1,
        expression_is_log1p=False,
        seed_sequence=np.random.SeedSequence(seed).spawn(4)[1],
    )
    metadata.update(
        reference_cell_type_key="cell_type",
        expression_source="X",
        reference_n_cells=int(source.n_obs),
        expression_backend="scdesign3",
        librarysize=10_000,
        expression_sampling="scdesign3_gaussian_copula",
        expression_is_log1p=False,
        scdesign3=model,
    )
    return ad.AnnData(
        X=counts, obs=obs, var=source.var.copy(), obsm=obsm, uns={"simulation": metadata}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="Ileum H5AD for scDesign3")
    mode.add_argument(
        "--spatial-only",
        action="store_true",
        help="Skip gene expression. Suitable for CTMap alone.",
    )
    parser.add_argument("--mapping", type=Path, default=MAPPING)
    parser.add_argument("--output", type=Path, help="New H5AD file")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Use a nonnegative seed.")
    base = "data/spatial" if args.spatial_only else "data/simulation"
    output = args.output or Path(base) / f"{PREFIX}_seed_{args.seed}.h5ad"
    if output.exists():
        parser.error(f"File already exists: {output}. Choose another --output.")
    reference = None
    if args.reference:
        if not args.reference.is_file() or not args.mapping.is_file():
            parser.error("Both the ileum reference and mapping must exist.")
        # Load embedded R before AnnData to avoid conflicts between native libraries.
        try:
            from rpy2 import robjects
        except Exception as exc:
            raise RuntimeError(
                "Install the expression environment described in the simulation guide."
            ) from exc
        print(robjects.r("R.version.string")[0])
        import anndata as ad

        reference = ad.read_h5ad(args.reference)
    data = simulate(args.seed, reference, args.mapping)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / "section.h5ad"
        data.write_h5ad(staged, compression="gzip")
        # Publish only a complete file and never overwrite an existing seed.
        import os

        os.link(staged, output)
    print(f"{data.n_obs} cells, {data.n_vars} genes -> {output}")


if __name__ == "__main__":
    main()
