"""Redraw Figure 10 (basin controls) from the saved analysis tables.

Figure 10 has three panels: the median gap across runoff-ratio terciles, the
same across precipitation-seasonality terciles, and the Spearman screen of
eight catchment attributes with spatial block-bootstrap intervals.  The
plotting code lives in ``analyze_basin_controls.make_figure`` so that the
analysis run and this redraw cannot drift apart.

Reads the two CSVs that the analysis writes, so the redraw does not need the
CAMELS attribute files or the prediction bundles.  Run from anywhere:

    uv run --with pandas --with scipy --with matplotlib --with numpy \
        python -m streamflow_benchmark.figures.remake_fig10_from_csv.py
"""

from __future__ import annotations

import pathlib
import shutil
import sys

import pandas as pd

SRC = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC))

import streamflow_benchmark.analysis.analyze_basin_controls as controls  # noqa: E402

MS_DIR = (
    ROOT / "figures" / "paper"
)
STEM = "fig10_basin_controls"


def main() -> None:
    terc = pd.read_csv(controls.OUT_DIR / "basin_controls_terciles.csv")
    screen_df = pd.read_csv(controls.OUT_DIR / "basin_controls_correlations.csv")

    controls.make_figure(None, terc, screen_df)

    MS_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        src = controls.FIG_DIR / f"{STEM}.{suffix}"
        shutil.copy2(src, MS_DIR / f"{STEM}.{suffix}")
        print(f"wrote {src}")
        print(f"wrote {MS_DIR / f'{STEM}.{suffix}'}")


if __name__ == "__main__":
    main()
