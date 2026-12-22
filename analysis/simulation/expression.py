"""Cell-type-specific scDesign3 fitting and count simulation for the villus model."""

import numpy as np
import pandas as pd


def _sample_expression_counts(expression, librarysize, rng, expression_is_log1p):
    """Draw fixed-total pseudo-counts without densifying sparse expression."""
    from scipy import sparse

    is_sparse = sparse.issparse(expression)
    if is_sparse:
        expression = sparse.csr_matrix(expression, dtype=np.float64, copy=True)
        expression.sum_duplicates()
        expression.sort_indices()
        expression.eliminate_zeros()
        values = expression.data
    else:
        expression = np.asarray(expression, dtype=np.float64)
        values = expression
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            "Selected donor expression must be finite and nonnegative. "
            "Centered/scaled expression is not a valid source for pseudo-counts."
        )

    if is_sparse:
        counts = np.zeros(expression.nnz, dtype=np.int64)
    else:
        counts = np.zeros(expression.shape, dtype=np.int64)
    for row in range(expression.shape[0]):
        if is_sparse:
            start, stop = expression.indptr[row : row + 2]
            weights = expression.data[start:stop]
        else:
            columns = np.flatnonzero(expression[row] > 0)
            weights = expression[row, columns]
        if weights.size == 0:
            raise ValueError(
                f"Selected donor for simulated row {row} has zero total expression; "
                "cannot construct gene probabilities."
            )
        if expression_is_log1p:
            # Proportional to expm1(weights), evaluated without overflow.
            weights = np.exp(weights - weights.max()) * (-np.expm1(-weights))
        else:
            weights = weights / weights.max()
        probabilities = weights / weights.sum()
        draw = rng.multinomial(librarysize, probabilities)
        if is_sparse:
            counts[start:stop] = draw
        else:
            counts[row, columns] = draw
    if is_sparse:
        result = sparse.csr_matrix(
            (counts, expression.indices.copy(), expression.indptr.copy()),
            shape=expression.shape,
        )
        result.eliminate_zeros()
        return result
    return counts


def sample_expression(
    source,
    pools,
    names,
    type_codes,
    obs_names,
    *,
    librarysize,
    noise_scale,
    reference_mode,
    count_mode,
    n_cores,
    expression_is_log1p,
    seed_sequence,
):
    """Run the R backend with explicit, locally scoped conversion rules.

    Notebook/task execution contexts may not inherit rpy2's active converter.
    Establish its default rules before importing scDesign3Py or constructing a
    model. scDesign3Py supplies its own nested NumPy/pandas converters at data
    boundaries; using those globally here would convert stored R model objects
    prematurely. The caller's original converter is restored even on failure.
    """
    try:
        from rpy2 import robjects as ro
        from rpy2.robjects.conversion import localconverter
    except Exception as exc:
        raise ImportError(
            "The scDesign3 backend could not load rpy2/R. Use a compatible "
            "rpy2/R installation and configure R_HOME and the R library search "
            "path before starting Python/Jupyter. "
            f"Original error: {exc}"
        ) from exc

    with localconverter(ro.default_converter):
        return _sample_scdesign3_expression_in_context(
            source,
            pools,
            names,
            type_codes,
            obs_names,
            librarysize=librarysize,
            noise_scale=noise_scale,
            reference_mode=reference_mode,
            count_mode=count_mode,
            n_cores=n_cores,
            expression_is_log1p=expression_is_log1p,
            seed_sequence=seed_sequence,
        )


def _sample_scdesign3_expression_in_context(
    source,
    pools,
    names,
    type_codes,
    obs_names,
    *,
    librarysize,
    noise_scale,
    reference_mode,
    count_mode,
    n_cores,
    expression_is_log1p,
    seed_sequence,
):
    """Fit scDesign3 NB marginals and a Gaussian copula separately per type.

    ``noise_scale`` multiplies the NBI dispersion alpha, where the marginal
    variance is mu + alpha * mu**2. Zero uses Poisson marginals with the fitted
    copula. Constant nonzero genes are still submitted to scDesign3; fitting
    errors are reported, never replaced by an unrelated noise model. scDesign3
    filters genes expressed in fewer than two reference cells to zero.
    """
    import importlib.metadata
    import anndata as ad
    from scipy import sparse

    if reference_mode not in {"counts", "pseudocounts"}:
        raise ValueError("scdesign3_reference_mode must be 'counts' or 'pseudocounts'.")
    if count_mode not in {"native", "fixed_librarysize"}:
        raise ValueError("scdesign3_count_mode must be 'native' or 'fixed_librarysize'.")
    if (
        isinstance(noise_scale, (bool, np.bool_))
        or not isinstance(noise_scale, (int, float, np.integer, np.floating))
        or not np.isfinite(noise_scale)
        or noise_scale < 0
    ):
        raise ValueError("scdesign3_noise_scale must be finite and nonnegative.")
    if (
        isinstance(n_cores, (bool, np.bool_))
        or not isinstance(n_cores, (int, np.integer))
        or n_cores < 1
    ):
        raise ValueError("scdesign3_n_cores must be a positive integer.")
    if librarysize is None:
        if reference_mode != "counts" or count_mode != "native":
            raise ValueError(
                "librarysize=None requires scDesign3 reference_mode='counts' and count_mode='native'."
            )
    elif (
        isinstance(librarysize, (bool, np.bool_))
        or not isinstance(librarysize, (int, np.integer))
        or librarysize < 1
    ):
        raise ValueError(
            "librarysize must be a positive integer or None for native scDesign3 counts."
        )
    if reference_mode == "counts" and expression_is_log1p:
        raise ValueError(
            "scDesign3 reference_mode='counts' requires raw counts; expression_is_log1p must be False."
        )

    target_index = pd.Index(obs_names).astype(str)
    if not target_index.is_unique:
        raise ValueError(
            "Simulated observation names must be unique for scDesign3 alignment."
        )
    # Internal names protect both R formulas and gene matching from punctuation,
    # duplicate reference var names, and cell-type names containing slashes.
    gene_ids = pd.Index([f"gene_{j}" for j in range(source.shape[1])])
    source = sparse.csr_matrix(source) if sparse.issparse(source) else np.asarray(source)

    try:
        import scDesign3Py
    except Exception as exc:
        raise ImportError(
            "The scDesign3 backend could not import scDesign3Py/R. Install scDesign3Py "
            "and the R scDesign3 package in the active environment. For embedded-R "
            "or libR.so errors, configure R_HOME and the R library search path before "
            "starting Python/Jupyter, use a compatible rpy2/R pair, then restart the "
            f"kernel. Original error: {exc}"
        ) from exc

    def package_version(name):
        try:
            return str(importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    def aligned_frame(value, rows, columns, stage):
        if not isinstance(value, pd.DataFrame):
            raise TypeError(
                f"scDesign3 {stage} must return a labeled pandas DataFrame (return_py=True)."
            )
        value = value.copy()
        value.index = value.index.astype(str)
        value.columns = value.columns.astype(str)
        if (
            not value.index.is_unique
            or not value.columns.is_unique
            or len(value.index) != len(rows)
            or len(value.columns) != len(columns)
            or set(value.index) != set(rows)
            or set(value.columns) != set(columns)
        ):
            raise ValueError(
                f"scDesign3 {stage} row/gene labels do not match the requested cells and genes."
            )
        return value.reindex(index=rows, columns=columns).astype(np.float64)

    row_chunks, col_chunks, data_chunks = [], [], []
    fitted_types, reference_counts, generated_counts = [], [], []
    zero_gene_counts, filtered_gene_counts, constant_gene_counts = [], [], []
    seed_records = []
    r_version, r_scdesign3_version = "unknown", "unknown"
    type_seeds = seed_sequence.spawn(len(names))
    for type_code, name in enumerate(names):
        positions = np.flatnonzero(type_codes == type_code)
        if not len(positions):
            continue
        pool = np.asarray(pools[type_code], dtype=int)
        if len(pool) < 2:
            raise ValueError(
                f"Cell type {name!r} needs at least two reference cells to fit scDesign3; found {len(pool)}."
            )
        ref_seed, fit_seed, sample_seed, total_seed = type_seeds[type_code].spawn(4)
        r_fit_seed = int(fit_seed.generate_state(1)[0] % (2**31 - 1))
        r_sample_seed = int(sample_seed.generate_state(1)[0] % (2**31 - 1))
        ref = source[pool, :].copy()
        if sparse.issparse(ref):
            ref.sum_duplicates()
            ref.eliminate_zeros()
            values = ref.data
        else:
            values = ref
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(
                f"Reference expression for cell type {name!r} must be finite and nonnegative."
            )
        if reference_mode == "counts":
            if np.any(values != np.floor(values)):
                raise ValueError(
                    f"Reference expression for cell type {name!r} is not integer count data. "
                    "Use a raw-count expression_layer, or explicitly select "
                    "scdesign3_reference_mode='pseudocounts' for normalized MERFISH expression."
                )
            if np.any(values >= float(np.iinfo(np.int64).max)):
                raise ValueError(
                    f"Reference counts for {name!r} exceed the supported integer range."
                )
            ref = sparse.csr_matrix(ref, dtype=np.int64)
        else:
            ref = sparse.csr_matrix(
                _sample_expression_counts(
                    ref,
                    int(librarysize),
                    np.random.default_rng(ref_seed),
                    expression_is_log1p,
                ),
                dtype=np.int64,
            )

        expressing = np.asarray((ref > 0).sum(axis=0)).ravel()
        active = np.flatnonzero(expressing > 0)
        if not len(active):
            raise ValueError(
                f"Reference expression for cell type {name!r} is all zero; scDesign3 cannot fit a profile."
            )
        if np.count_nonzero(expressing >= 2) < 2:
            raise ValueError(
                f"Cell type {name!r} needs at least two genes expressed in at least "
                "two reference cells for this scDesign3 Gaussian-copula backend."
            )
        active_genes = gene_ids[active]
        active_ref = ref[:, active]
        # Keep reference data sparse here; the wrapper itself densifies the
        # current type only when constructing its SingleCellExperiment.
        reference_obs = pd.DataFrame(
            {"scdesign3_cell_type": pd.Categorical(["reference_type"] * len(pool))},
            index=[f"reference_{j}" for j in range(len(pool))],
        )
        fit_adata = ad.AnnData(
            X=active_ref,
            obs=reference_obs,
            var=pd.DataFrame(index=active_genes),
        )
        requested_rows = target_index[positions]
        # The R implementation simplifies single-row parameter/simulation
        # matrices to vectors. Generate one auxiliary row to preserve dimensions
        # for singleton types, then discard it before assembling the output.
        model_rows = requested_rows
        if len(requested_rows) == 1:
            auxiliary_row = "__scdesign3_shape_guard__"
            while auxiliary_row in target_index:
                auxiliary_row = "_" + auxiliary_row
            model_rows = requested_rows.append(pd.Index([auxiliary_row]))
        stage = "initialization"
        try:
            model = scDesign3Py.scDesign3(
                n_cores=int(n_cores),
                parallelization="mcmapply",
                return_py=False,
            )
            model.set_r_random_seed(r_fit_seed)
            stage = "construct_data"
            constructed = model.construct_data(
                anndata=fit_adata,
                celltype="scdesign3_cell_type",
                corr_formula="1",
                default_assay_name="counts",
                return_py=True,
            )
            dat = constructed["dat"]
            if (
                not isinstance(dat, pd.DataFrame)
                or not len(dat)
                or "corr_group" not in dat
                or dat["corr_group"].nunique(dropna=False) != 1
                or dat["corr_group"].isna().any()
            ):
                raise ValueError(
                    "construct_data did not return one valid fitted correlation group."
                )
            new_covariate = dat.iloc[np.zeros(len(model_rows), dtype=int)].copy()
            new_covariate.index = model_rows
            stage = "fit_marginal"
            model.fit_marginal(
                mu_formula="1",
                sigma_formula="1",
                family_use="nb",
                usebam=False,
                return_py=False,
            )
            stage = "fit_copula"
            # Current R versions accept 'all', whereas the Python wrapper's
            # historical 'auto' default is no longer accepted by R. The copula
            # transformation draws random uniforms; keep it single-core so R's
            # ordinary set.seed controls these draws reproducibly.
            model.fit_copula(
                copula="gaussian",
                important_feature="all",
                n_cores=1,
                return_py=False,
            )
            stage = "extract_para"
            parameters = model.extract_para(new_covariate=new_covariate, return_py=True)
            mean = aligned_frame(parameters["mean_mat"], model_rows, active_genes, "mean_mat")
            sigma = aligned_frame(
                parameters["sigma_mat"], model_rows, active_genes, "sigma_mat"
            )
            zero = aligned_frame(parameters["zero_mat"], model_rows, active_genes, "zero_mat")
            mean_values = mean.to_numpy()
            if not np.all(np.isfinite(mean_values)) or np.any(mean_values < 0):
                raise ValueError(
                    "The fitted means contain invalid values; check scDesign3 model fit warnings."
                )
            expressed = mean_values > 0
            sigma_values = sigma.to_numpy()
            if np.any(~np.isfinite(sigma_values[expressed])) or np.any(
                sigma_values[expressed] <= 0
            ):
                raise ValueError(
                    "The fitted NB dispersion is nonfinite or nonpositive for an expressed gene."
                )
            if librarysize is not None:
                mean_totals = mean_values.sum(axis=1)
                if np.any(mean_totals <= 0):
                    raise ValueError(
                        "The fitted mean has a zero-total row, so librarysize cannot be applied."
                    )
                mean = mean.mul(int(librarysize) / mean_totals, axis=0)
            if noise_scale > 0:
                sigma = sigma * float(noise_scale)
                if np.any(~np.isfinite(sigma.to_numpy()[expressed])) or np.any(
                    sigma.to_numpy()[expressed] <= 0
                ):
                    raise ValueError(
                        "Scaled NB dispersion overflows or underflows; choose a less extreme noise scale."
                    )
            # Filtered genes have zero means and NA dispersion, which R ignores.
            # The exact Poisson branch avoids qNBI's rejection of sigma == 0.
            stage = "simu_new"
            model.set_r_random_seed(r_sample_seed)
            generated = model.simu_new(
                mean_mat=mean,
                sigma_mat=sigma,
                zero_mat=zero,
                new_covariate=new_covariate,
                family_use="poisson" if noise_scale == 0 else "nb",
                important_feature="all",
                nonnegative=True,
                nonzerovar=False,
                return_py=True,
            )
            generated = aligned_frame(generated, model_rows, active_genes, "simu_new")
            generated = generated.loc[requested_rows]
        except Exception as exc:
            raise RuntimeError(
                f"scDesign3 {stage} failed for cell type {name!r}: {exc}. "
                "No donor-sampling or alternate-noise fallback was used. For R loading "
                "errors, check the active R/rpy2 installation and restart the kernel "
                "after configuring R_HOME and the R library search path."
            ) from exc

        counts = generated.to_numpy()
        if (
            not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or np.any(counts != np.floor(counts))
            or np.any(counts >= float(np.iinfo(np.int64).max))
        ):
            raise ValueError(
                f"scDesign3 returned invalid integer counts for cell type {name!r}."
            )
        counts = sparse.csr_matrix(counts, dtype=np.int64)
        if count_mode == "fixed_librarysize":
            if np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
                raise ValueError(
                    f"scDesign3 generated a zero-total cell for type {name!r}; "
                    "fixed_librarysize cannot resample its gene probabilities. "
                    "Try native output, a larger librarysize, or a lower noise scale."
                )
            counts = _sample_expression_counts(
                counts,
                int(librarysize),
                np.random.default_rng(total_seed),
                False,
            )
        coo = counts.tocoo()
        row_chunks.append(positions[coo.row])
        col_chunks.append(active[coo.col])
        data_chunks.append(coo.data)
        fitted_types.append(str(name))
        reference_counts.append(len(pool))
        generated_counts.append(len(positions))
        zero_gene_counts.append(int(np.count_nonzero(expressing == 0)))
        filtered_gene_counts.append(int(np.count_nonzero(expressing == 1)))
        minima = np.asarray(active_ref.min(axis=0).toarray()).ravel()
        maxima = np.asarray(active_ref.max(axis=0).toarray()).ravel()
        constant_gene_counts.append(int(np.count_nonzero((minima == maxima) & (maxima > 0))))
        seed_records.append(
            [
                int(ref_seed.generate_state(1)[0]),
                r_fit_seed,
                r_sample_seed,
                int(total_seed.generate_state(1)[0]),
            ]
        )
        if r_version == "unknown":
            try:
                from rpy2 import robjects as ro

                r_version = str(ro.r("R.version.string")[0])
                r_scdesign3_version = str(
                    ro.r('as.character(packageVersion("scDesign3"))')[0]
                )
            except Exception:
                # Version discovery is diagnostic only and does not affect counts.
                pass
        del model, constructed, fit_adata, parameters, generated, ref, active_ref

    expression = (
        sparse.csr_matrix(
            (
                np.concatenate(data_chunks),
                (np.concatenate(row_chunks), np.concatenate(col_chunks)),
            ),
            shape=(len(type_codes), source.shape[1]),
            dtype=np.int64,
        )
        if data_chunks
        else sparse.csr_matrix((len(type_codes), source.shape[1]), dtype=np.int64)
    )
    metadata = {
        "backend": "scdesign3",
        "reference_mode": str(reference_mode),
        "count_mode": str(count_mode),
        "noise_scale": float(noise_scale),
        "noise_definition": "NB variance = mu + noise_scale * fitted_dispersion * mu^2; zero uses Poisson marginals with fitted copula",
        "copula": "gaussian",
        "mu_formula": "1",
        "sigma_formula": "1",
        "correlation_feature_selection": "all retained genes",
        "copula_n_cores": 1,
        "fit_scope": "one reference-only model per assigned cell type; no region covariates",
        "librarysize": -1 if librarysize is None else int(librarysize),
        "librarysize_none_sentinel": -1,
        "librarysize_behavior": "exact total after multinomial resampling"
        if count_mode == "fixed_librarysize"
        else (
            "expected total; realized total is random"
            if librarysize is not None
            else "reference fitted means; realized total is random"
        ),
        "fixed_total_note": "multinomial resampling changes NB marginal variances and adds sampling noise"
        if count_mode == "fixed_librarysize"
        else "none",
        "fitted_cell_types": fitted_types,
        "reference_cells_per_type": np.asarray(reference_counts, dtype=np.int64),
        "generated_cells_per_type": np.asarray(generated_counts, dtype=np.int64),
        "all_zero_genes_per_type": np.asarray(zero_gene_counts, dtype=np.int64),
        "scdesign3_filtered_rare_genes_per_type": np.asarray(
            filtered_gene_counts, dtype=np.int64
        ),
        "constant_nonzero_genes_per_type": np.asarray(constant_gene_counts, dtype=np.int64),
        "constant_nonzero_gene_policy": "submit to scDesign3 fit; fail explicitly on invalid fit",
        "seed_columns": ["reference_counts", "r_fit", "r_sample", "fixed_total"],
        "seeds_per_type": np.asarray(seed_records, dtype=np.int64).reshape(-1, 4),
        "n_cores": int(n_cores),
        "scDesign3Py_version": package_version("scDesign3Py"),
        "seed_reproducibility_scope": "single-core R fitting and sampling; multicore reproducibility not guaranteed",
        "rpy2_conversion": "scoped_default_converter",
        "rpy2_version": package_version("rpy2"),
        "R_version": r_version,
        "R_scDesign3_version": r_scdesign3_version,
    }
    return expression, metadata
