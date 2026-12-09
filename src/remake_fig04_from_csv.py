"""Redraw Figure 4 (capacity and depth) as a depth-row small multiple.

The old version put six lines into two panels: three depths per model, each
connected across tiers.  The six lines crossed repeatedly and the depth was
encoded twice (line style and marker), so the panel read as spaghetti.

This version splits the figure into three rows, one per depth, and keeps two
columns for the two metrics.  Each small panel carries only two lines, LSTM
and Mamba-3, so the model comparison is direct and no lines cross.  Points
are seed means, bars are one standard deviation, and the x axis is the
trainable parameter count on a log scale.

Reads the plotted-data CSV that ships beside the manuscript figure.  Only the
standard library and matplotlib are used.  Writes both PNG and PDF to the
paper figure directory and to the manuscript figure directory.

    python experiment/src/remake_fig04_from_csv.py
"""

from __future__ import annotations

import csv
import math
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = pathlib.Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "experiment" / "src"))

from figure_style import COLOR_LSTM, COLOR_MAMBA, apply_house_style  # noqa: E402

CSV_PATH = (
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source"
    / "figures" / "results" / "fig04_param_scaling_all_layers_data.csv"
)
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results",
)
STEM = "fig04_param_scaling_all_layers"

MODELS = ("LSTM", "Mamba-3")
COLORS = {"LSTM": COLOR_LSTM, "Mamba-3": COLOR_MAMBA}
MARKERS = {"LSTM": "o", "Mamba-3": "^"}
LAYERS = (1, 2, 3)
METRICS = (("nse", "Test NSE"), ("kge", "Test KGE"))


def read_rows(path: pathlib.Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "model": row["model"].strip(),
                "tier": int(row["tier"]),
                "depth": int(row["depth"]),
                "params": float(row["params"]),
                "nse": float(row["median_nse"]),
                "kge": float(row["median_kge"]),
            })
    return rows


def summarise(rows, model, depth, metric):
    """Mean, SD and parameter count over the seeds of one configuration."""
    group = [r for r in rows
             if r["model"] == model and r["depth"] == depth]
    tiers = sorted({r["tier"] for r in group})
    out = []
    for tier in tiers:
        values = [r[metric] for r in group if r["tier"] == tier]
        params = statistics.mean(
            r["params"] for r in group if r["tier"] == tier)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        out.append((params, statistics.mean(values), sd))
    return out


def main() -> None:
    rows = read_rows(CSV_PATH)
    apply_house_style()
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
    })

    fig, axes = plt.subplots(
        3, 2, figsize=(7.2, 4.75), sharex=True, sharey="col",
        gridspec_kw={"hspace": 0.18, "wspace": 0.12})

    for depth in LAYERS:
        for col, (metric, title) in enumerate(METRICS):
            ax = axes[depth - 1, col]
            for model in MODELS:
                pts = summarise(rows, model, depth, metric)
                x = [p[0] for p in pts]
                y = [p[1] for p in pts]
                sd = [p[2] for p in pts]
                ax.errorbar(
                    x, y, yerr=sd, fmt=MARKERS[model] + "-",
                    color=COLORS[model], ecolor=COLORS[model],
                    elinewidth=0.9, capsize=2.5, capthick=0.8,
                    ms=4.6, lw=1.3, alpha=0.95, zorder=3,
                )
            ax.set_xscale("log")
            ax.set_xlim(1.35e5, 1.25e6)
            ax.grid(axis="y", alpha=0.22, linewidth=0.6)
            ax.grid(axis="x", alpha=0.10, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=3, width=0.7)
            if depth == 1:
                ax.set_title(f"({'ab'[col]}) {title}", loc="left", pad=6)
            if col == 0:
                ax.set_ylabel(f"{depth} layer" + ("s" if depth > 1 else ""))
            if depth == 3:
                ax.set_xlabel("Trainable parameters")
            else:
                ax.tick_params(labelbottom=False)
            if col == 1:
                ax.tick_params(labelright=False)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(2, 5)))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=()))
            ax.xaxis.set_major_formatter(FuncFormatter(
                lambda value, _pos: f"{value / 1e3:,.0f}K"
                if value < 1e6 else f"{value / 1e6:g}M"))

    handles = [
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=4.6, lw=1.3,
               label=m)
        for m in MODELS
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 0.995), handlelength=2.0,
               columnspacing=1.6)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.10)

    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out / f"{STEM}.{suffix}"
            fig.savefig(target, dpi=300, bbox_inches="tight")
            print(f"saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
