# Score brain partitions

Run [the study workflow](../../README.md) first. From the repository root in the CTMap environment, evaluate all ordinary cuts of the saved brain fit against `parcellation_division`.

```bash
python analysis/metrics/real_data/score_brain.py --methods ctmap
```

The default inputs are `data/brain.h5ad` and `results/brain120/domains.csv`. The default output is `results/brain_metrics.csv`. Choose a new output path for each invocation. Pass `--ctmap` to read another fit directory, a single `dynamic_domains.csv` or an original long-format `labels.csv`.

## Compare methods

For an input that already contains the fine structure annotations, score both levels together. List only the methods with completed fits. If the section has division labels only, omit `--columns`.

```bash
python analysis/metrics/real_data/score_brain.py \
  --reference data/brain.h5ad \
  --columns parcellation_division parcellation_structure_v3 \
  --methods ctmap banksy cellcharter novae spagcn spatial_lda \
  --output results/brain_all_methods.csv
```

The [benchmark runners](../../benchmarks/README.md) write to `results/benchmark/<method>/zhuang_abca_3/`. Use `--benchmark-root` or `--dataset-id` to change those locations. A CSV with `cell_id` and one or more annotation columns is also accepted as `--reference`. Supply one row per retained cell.

The scorer aligns unique cell IDs before excluding missing reference labels separately for each annotation. It rejects incomplete predictions on evaluated cells and reports AMI, ARI, homogeneity, completeness, V-measure and the number of distinct labels among those cells. Every eligible partition is retained, including repeated domain counts. The output identifies each run and its source file.
