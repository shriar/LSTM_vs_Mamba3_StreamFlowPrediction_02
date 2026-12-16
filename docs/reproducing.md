# Reproducing the paper

All commands are run from the repository root after installing the environment
(`docs/installation.md`) and building the data (`docs/data.md`).

## Pipeline overview

1. **Validation-only search.** Both architectures use the same 13-draw Latin-hypercube
   grid on a 150-basin subset (`recipes/sweeps/matched.json`). The locked recipes are
   `recipes/lstm.json` and `recipes/mamba3.json`.
2. **Training ladder.** Three capacity tiers crossed with three depths give nine
   matched pairs. `run_all_tiers.py` launches one `train_val.py` subprocess per cell;
   `train_val.py` never opens the test split.
3. **Test evaluation.** `run_test_all.py` walks the pre-registered cells in
   `recipes/eval_manifest.json` and calls `eval_test.py` once per cell. Test scores are
   not used for any model selection.
4. **Statistics and figures.** Seed aggregation, bootstrap intervals, equivalence tests
   and figure/table generation read the per-cell outputs.

## Example commands

```bash
# Build the data and split (see docs/data.md)
python src/data_utils.py --build
python src/data_utils.py --split

# Train one cell
python src/train_val.py --model lstm --tier 1 --depth 1 --epochs 60 --seed 1 \
    --config recipes/lstm.json

# Train a depth/tier ladder (dry-run first to inspect the queue)
python src/run_all_tiers.py --dry-run --tiers 1 --lstm-layers 1 --mamba-layers 3 --seeds 1

# Validation-only HPO driver
python src/hpo.py recipes/sweeps/matched.json --dry-run

# Evaluate all pre-registered test cells (dry-run first)
python src/run_test_all.py --dry-run
python src/run_test_all.py

# Seed aggregation and statistics
python src/stats_multiseed.py

# LaTeX table fragments (written to results/tables/)
python src/make_tables.py

# Figures (written to figures/)
python src/make_figures.py
python src/plot_figures.py
```

## Analysis modules

- `src/analyze_basin_controls.py` — basin controls on the Tier-1 skill gap
- `src/analyze_hpo.py` — HPO draw and sensitivity summaries
- `src/analyze_hydrology_cross.py` — cross-analysis of basin controls and error signatures
- `src/mechanism_extract.py` — validation-slice state and water-balance diagnostics
- `src/effective_capacity.py` — parameter, state-size, FLOP and runtime accounting
- `src/audit_kge.py`, `src/audit_zero_flow.py` — metric implementation checks
- `scripts/aggregate_seed_table.py`, `scripts/aggregate_mechanism.py` — aggregation helpers

## Outputs

Generated files are written to git-ignored directories: `output/` (training runs),
`results/` (test metrics, statistics, tables), `figures/` (figures and plotted CSVs) and
`logs/`. The repository intentionally excludes those artefacts; all numbers in the
paper come from rerunning the locked recipes and manifest.

## Determinism

The LSTM is bitwise reproducible on one machine for a fixed seed. Mamba-3 is not, because
its fused kernels are not deterministic. Report the seed count rather than a single run.
