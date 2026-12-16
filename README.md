# CAMELS daily streamflow benchmark: Mamba-3 vs CuDNN LSTM

Code for the manuscript *A controlled protocol for comparing sequence models on daily
streamflow: Mamba-3 against LSTM on 671 basins*.

This repository contains the data-preparation, training, tuning, evaluation, analysis and
figure-generation code for the paper. It does **not** include the CAMELS data, model
checkpoints or run outputs; those are rebuilt with the steps below.

## Documentation

- [Installation](docs/installation.md) — environment, pinned packages and HydroDL
- [Data](docs/data.md) — CAMELS v1.2 download, checksums and the fixed split
- [Reproducing the paper](docs/reproducing.md) — training, evaluation, statistics, tables and figures
- [Repository layout](docs/repository_layout.md) — what lives where

## Repository layout

| Path | Contents |
|---|---|
| `src/streamflow_benchmark/core/` | paths, configuration, constants, data download and preprocessing |
| `src/streamflow_benchmark/models/` | LSTM and Mamba-3 models, training and inference helpers |
| `src/streamflow_benchmark/workflow/` | train, tune, test-evaluate and analysis entry points |
| `src/streamflow_benchmark/analysis/` | statistics, significance tests, diagnostics and aggregation |
| `src/streamflow_benchmark/figures/` | paper figures, graphical abstract, architecture drawing and tables |
| `recipes/` | locked model recipes, HPO grids and the evaluation manifest |
| `tests/` | unit and provenance checks |
| `data/` | tracked split specification, gauge list and input metadata |
| `docs/` | installation, data and reproduction documentation |

## Quick start

```bash
# 1. Environment (see docs/installation.md for HydroDL)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/mhpi/hydroDL.git
pip install -e .

# 2. Data: download CAMELS v1.2 and build the fixed 15/4/15 split
python -m streamflow_benchmark.core.data_utils --build
python -m streamflow_benchmark.core.data_utils --split

# 3. Train one cell (validation scored every epoch; test split never opened)
python -m streamflow_benchmark.workflow.train_val --model lstm --tier 1 --depth 1 \
    --epochs 60 --seed 1 --config recipes/lstm.json

# 4. Validation-only tuning driver (optional example)
python -m streamflow_benchmark.workflow.hpo recipes/sweeps/matched.json --dry-run

# 5. Evaluate the pre-registered test cells once
python -m streamflow_benchmark.workflow.run_test_all --dry-run
python -m streamflow_benchmark.workflow.run_test_all

# 6. Paper statistics, tables and figures
python -m streamflow_benchmark.analysis.stats_multiseed
python -m streamflow_benchmark.figures.make_tables
python -m streamflow_benchmark.figures.make_figures
```

The split is fixed by the SHA-256 digest in `data/split.json`:

```
9efbe60e790965f203b037d7e630828f7fe36285d4c86ee5c3ddbd93ec13cc58
```

Do not change it. `train_val.py` never reads the test slice; `eval_test.py` is the only
entry point that may open it, and only for cells listed in `recipes/eval_manifest.json`.

## Reproducibility and determinism

- The LSTM is bitwise reproducible on one machine for a fixed seed.
- Mamba-3 is not bitwise reproducible because its fused kernels are not deterministic;
  every benchmark cell is therefore reported with its seed count (five seeds at the
  Tier-1 closest pair, two at other configurations).
- Runs used one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Python 3.13, PyTorch
  2.13.0+cu130, CUDA 13.0, `mamba-ssm` 2.3.2.post1 and `causal-conv1d` 1.7.0.

## Citation

If you use this code, please cite the manuscript (see `CITATION.cff`):

> Md. Shahriar. *A controlled protocol for comparing sequence models on daily streamflow:
> Mamba-3 against LSTM on 671 basins*. Submitted to Computers & Geosciences.

Repository: https://github.com/shriar/LSTM_vs_Mamba3_StreamFlowPrediction_02

## License

MIT. See `LICENSE`.
