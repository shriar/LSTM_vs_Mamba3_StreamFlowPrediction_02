# Reproducing the paper

All commands are run from the repository root after installing the environment
(`docs/installation.md`) and building the data (`docs/data.md`).

## Pipeline overview

1. **Validation-only search.** Both architectures use the same 13-draw Latin-hypercube
   grid on a 150-basin subset (`recipes/sweeps/matched.json`). The locked recipes are
   `recipes/lstm.json` and `recipes/mamba3.json`.
2. **Training ladder.** Three capacity tiers crossed with three depths give nine
   matched pairs. `run_all_tiers` launches one `train_val` process per cell;
   `train_val` never opens the test split.
3. **Test evaluation.** `run_test_all` walks the pre-registered cells in
   `recipes/eval_manifest.json` and calls `eval_test` once per cell. Test scores are
   not used for any model selection.
4. **Statistics and figures.** Seed aggregation, bootstrap intervals, equivalence tests
   and figure/table generation read the per-cell outputs.

## Example commands

```bash
# Build the data and split (see docs/data.md)
python -m streamflow_benchmark.core.data_utils --build
python -m streamflow_benchmark.core.data_utils --split

# Train one cell
python -m streamflow_benchmark.workflow.train_val --model lstm --tier 1 --depth 1 \
    --epochs 60 --seed 1 --config recipes/lstm.json

# Train a depth/tier ladder (dry-run first to inspect the queue)
python -m streamflow_benchmark.workflow.run_all_tiers --dry-run --tiers 1 \
    --lstm-layers 1 --mamba-layers 3 --seeds 1

# Validation-only HPO driver
python -m streamflow_benchmark.workflow.hpo recipes/sweeps/matched.json --dry-run

# Evaluate all pre-registered test cells (dry-run first)
python -m streamflow_benchmark.workflow.run_test_all --dry-run
python -m streamflow_benchmark.workflow.run_test_all

# Seed aggregation and statistics
python -m streamflow_benchmark.analysis.stats_multiseed

# LaTeX table fragments (written to results/tables/)
python -m streamflow_benchmark.figures.make_tables

# Figures (written to figures/)
python -m streamflow_benchmark.figures.make_figures
python -m streamflow_benchmark.figures.plot_figures
```

## Analysis modules

- `streamflow_benchmark.analysis.analyze_basin_controls` — basin controls on the Tier-1 skill gap
- `streamflow_benchmark.analysis.analyze_hpo` — HPO draw and sensitivity summaries
- `streamflow_benchmark.analysis.analyze_hydrology_cross` — cross-analysis of basin controls and error signatures
- `streamflow_benchmark.workflow.mechanism_extract` — validation-slice state and water-balance diagnostics
- `streamflow_benchmark.workflow.effective_capacity` — parameter, state-size, FLOP and runtime accounting
- `streamflow_benchmark.analysis.audit_kge`, `streamflow_benchmark.analysis.audit_zero_flow` — metric implementation checks
- `streamflow_benchmark.analysis.aggregate_seed_table`, `streamflow_benchmark.analysis.aggregate_mechanism` — aggregation helpers

## Outputs

Generated files are written to git-ignored directories: `output/` (training runs),
`results/` (test metrics, statistics, tables), `figures/` (figures and plotted CSVs) and
`logs/`. The repository intentionally excludes those artefacts; all numbers in the
paper come from rerunning the locked recipes and manifest.

## Determinism

The LSTM is bitwise reproducible on one machine for a fixed seed. Mamba-3 is not, because
its fused kernels are not deterministic. Report the seed count rather than a single run.
