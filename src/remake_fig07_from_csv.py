"""Redraw Figure 7 (spatial comparison) from its saved plotted-data CSV.

The figure is the 2x2 spatial panel from ``plot_figures.figure6_spatial``:
top row 1:1 basin scatters for NSE and KGE coloured by the Mamba minus LSTM
delta, bottom row CONUS maps of the same deltas.  This remake keeps every
element identical except one: the circles in the two map panels have no
outline (``edgecolors='none'``, no linewidths), so no dark rim competes with
the colour fill.

Reads the plotted-data CSV that ships beside the manuscript figure.  Only the
standard library, numpy, and matplotlib are used (no pandas).  Writes both
PNG and PDF to the paper figure directory and to the manuscript figure
directory.

    python experiment/src/remake_fig07_from_csv.py
"""

from __future__ import annotations

import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment" / "src"))

from figure_style import (  # noqa: E402
    COLOR_LSTM,
    COLOR_MAMBA,
    apply_house_style,
)

CSV_PATH = (
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source"
    / "figures" / "results" / "fig07_spatial_data.csv"
)
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results",
)
STEM = "fig07_spatial"

# Same drawing constants as plot_figures.figure6_spatial.
FIGSIZE = (12, 8)
SCATTER_S = 12
SCATTER_ALPHA = 0.75
MAP_S = 18
MAP_ALPHA = 0.85
CMAP = LinearSegmentedColormap.from_list(
    "mamba_lstm_div", [COLOR_MAMBA, "#F7F7F7", COLOR_LSTM]
)
VMIN = -0.3
VMAX = 0.3
LON_LIM = (-125, -66)
LAT_LIM = (24, 50)
AXIS_LIM = (-2.0, 1.0)


def read_rows(path: pathlib.Path) -> dict[str, np.ndarray]:
    """Read the plotted data into column arrays, keeping CSV row order."""
    columns: dict[str, list] = {
        key: []
        for key in (
            "NSE_LSTM", "KGE_LSTM", "NSE_Mamba", "KGE_Mamba",
            "gauge_lat", "gauge_lon", "dNSE", "dKGE",
        )
    }
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key in columns:
                columns[key].append(float(row[key]))
    return {key: np.asarray(values, dtype=float) for key, values in columns.items()}


def main() -> None:
    data = read_rows(CSV_PATH)
    apply_house_style()

    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    gs = fig.add_gridspec(2, 2)

    # Top row: 1:1 basin scatters, clipped to [-2, 1] with an outside count.
    for i, (metric, dcol) in enumerate([("NSE", "dNSE"), ("KGE", "dKGE")]):
        ax = fig.add_subplot(gs[0, i])
        x = data[f"{metric}_LSTM"]
        y = data[f"{metric}_Mamba"]
        lo, hi = AXIS_LIM
        inside = (x >= lo) & (x <= hi) & (y >= lo) & (y <= hi)
        n_out = int((~inside).sum())
        ax.scatter(
            x[inside], y[inside], c=data[dcol][inside], cmap=CMAP,
            vmin=VMIN, vmax=VMAX, s=SCATTER_S, alpha=SCATTER_ALPHA,
            edgecolors="none",
        )
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"LSTM {metric}")
        ax.set_ylabel(f"Mamba {metric}")
        ax.set_title(f"{'(a)' if i == 0 else '(b)'}  1:1 basin {metric}")
        ax.set_aspect("equal", adjustable="box")
        if n_out:
            ax.text(
                0.03, 0.93, f"{n_out} basins outside axis\n(Mamba-3 blow-ups)",
                transform=ax.transAxes, fontsize=7, va="top", color="#7a1f1f",
            )

    # Bottom row: CONUS maps.  No circle outline in either map panel.
    for i, (dcol, title) in enumerate([
        ("dNSE", "(c) ΔNSE (Mamba − LSTM)"),
        ("dKGE", "(d) ΔKGE (Mamba − LSTM)"),
    ]):
        ax = fig.add_subplot(gs[1, i])
        sc = ax.scatter(
            data["gauge_lon"], data["gauge_lat"],
            c=data[dcol], cmap=CMAP, vmin=VMIN, vmax=VMAX,
            s=MAP_S, alpha=MAP_ALPHA, edgecolors="none",
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title)
        ax.set_xlim(*LON_LIM)
        ax.set_ylim(*LAT_LIM)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(dcol.replace("d", "Δ"))

    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out / f"{STEM}.{suffix}"
            fig.savefig(target, dpi=300, bbox_inches="tight")
            print(f"saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
