# Comparison methods

Run the commands from the repository root. Each method uses a separate Python environment. See the method guides for the inputs, preprocessing and output format. The [environment snapshots](environments/) record package versions, including platform-specific builds. They are reference lists for the individual environments. CUDA packages and older Python versions can require platform-specific installation steps.

| Method guide | Simulation grid | Brain grid | Environment |
| --- | --- | --- | --- |
| [BANKSY](banksy/README.md) | [20 resolutions, weight 0.4](simulation/banksy.yaml) | [180 resolutions, five weights](brain/banksy.yaml) | [CPU](environments/banksy_cpu.txt) or [GPU](environments/banksy_gpu.txt) |
| [CellCharter](cellcharter/README.md) | [2–5 clusters, three layers](simulation/cellcharter.yaml) | [2–115 clusters, one to four layers](brain/cellcharter.yaml) | [CUDA](environments/cellcharter.txt) |
| [Novae](novae/README.md) | [2–5 domains](simulation/novae.yaml) | [2–120 domains](brain/novae.yaml) | [CUDA](environments/novae.txt) |
| [spaGCN](spagcn/README.md) | [20 resolutions](simulation/spagcn.yaml) | [180 resolutions](brain/spagcn.yaml) | [CPU](environments/spagcn_cpu.txt) or [GPU](environments/spagcn_gpu.txt) |
| [spatial-LDA](spatial_lda/README.md) | [2–5 topics, penalty 0.1](simulation/spatial_lda.yaml) | [2–120 topics, three penalties](brain/spatial_lda.yaml) | [Python 3.7 fitter](environments/spatial_lda_gpu.txt) |

The simulation uses the bundled seed 153 H5AD by default. To preview a grid, append `--dry-run`. For example, the following commands display the BANKSY plans.

```bash
python analysis/benchmarks/banksy/run.py simulation --seed 153 --dry-run
python analysis/benchmarks/banksy/run.py brain --dry-run
```

To fit the models, remove `--dry-run` and run in the appropriate environment. For spatial-LDA, first export the inputs in the CTMap environment using [prepare.py](spatial_lda/prepare.py). The legacy environment is only needed for fitting. For the brain, use the same [prepared section](../README.md) at `data/brain.h5ad` across all methods. Preserve the observation IDs and row order.

Each runner writes beneath `results/benchmark/<method>/<dataset_id>/`. The simulation dataset ID is the filename stem, such as `sim_hierarchical_sc3_new_v2_2.0_seed_153`. The brain dataset ID is `zhuang_abca_3`. Keep the completed fit directories and their metadata together. Return to the CTMap environment to run the [simulation scorer](../metrics/simulation/README.md) or [brain scorer](../metrics/real_data/README.md). The number of distinct predicted domains can differ from the requested count.
