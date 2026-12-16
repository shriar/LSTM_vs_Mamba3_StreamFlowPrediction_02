# Repository layout

```
.
├── README.md
├── CITATION.cff
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── docs/
├── data/
│   ├── README.md
│   ├── split.json
│   ├── manifest.json
│   ├── gauge_ids.csv
│   ├── us_states.geojson
│   ├── raw/layout.json
│   └── preprocessed/attrs_order.json
├── recipes/
│   ├── lstm.json
│   ├── mamba3.json
│   ├── eval_manifest.json
│   └── sweeps/
├── src/
│   └── streamflow_benchmark/
│       ├── core/
│       ├── models/
│       ├── workflow/
│       ├── analysis/
│       └── figures/
└── tests/
```

## Package modules

### `streamflow_benchmark.core`

- `paths.py` — repository-relative path definitions
- `constants.py` — forcing and 35 static-attribute definitions
- `config.py` — experiment configuration defaults
- `data_utils.py` — CAMELS download, preprocessing, split and scaling

### `streamflow_benchmark.models`

- `CudnnLstmModel.py` — CuDNN LSTM wrapper
- `mamba_model.py` — Mamba-1/2/3 streamflow model
- `training.py`, `evaluation.py`, `inference.py` — training loops and scoring helpers

### `streamflow_benchmark.workflow`

- `train_val.py` — training-only entry point (never opens the test split)
- `hpo.py` — validation-only HPO driver
- `run_all_tiers.py` — batch training runner
- `eval_test.py` — the only entry point allowed to open the test slice
- `run_test_all.py` — walks cells registered in `recipes/eval_manifest.json`
- `mechanism_extract.py`, `effective_capacity.py` — diagnostics and capacity accounting

### `streamflow_benchmark.analysis`

- `stats_multiseed.py` — seed aggregation, bootstrap CIs and TOST
- `sign_test_lstm_vs_mamba.py` — paired sign, Wilcoxon and blocked permutation tests
- `analyze_basin_controls.py`, `analyze_hpo.py`, `analyze_hydrology_cross.py`
- `audit_kge.py`, `audit_zero_flow.py`
- `figure_source.py` — resolves manifest cells to run/test artefacts
- `aggregate_seed_table.py`, `aggregate_mechanism.py` — aggregation helpers

### `streamflow_benchmark.figures`

- `figure_style.py`, `make_figures.py`, `plot_figures.py`
- `make_tables.py`, `make_architecture_fig.py`, `make_graphical_abstract.py`
- `plot_camels_conus_distribution.py`
- `remake_fig*_from_csv.py` — redraw specific paper figures from plotted-data CSVs

## Tests

The `tests/` directory contains unit and provenance tests covering split protection,
manifest validation, HPO, statistics, metric definitions and figure resolution:

```bash
python -m unittest discover -s tests -v
```

Tests that require generated artefacts or a CUDA/HydroDL environment skip when those are
not available.
