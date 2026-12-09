"""Redraw fig08 (seasonal comparison) as paired dot plots from its CSV.

The old version put three columns (LSTM, Mamba, difference) into four heatmaps.
The difference column needed a second colour scale inside each panel, so its
colours could not be read against the colourbar.  This version keeps the same
numbers but draws each season as one row: a dot for the LSTM, a triangle for
Mamba-3, a connector, and the signed difference printed at the right.  One
scale per panel, no colourbars, and the gap is the visible length of the
connector.

Reads the plotted-data CSV that ships beside the manuscript figure, so the
redraw is reproducible without the prediction bundles.  Only the standard
library and matplotlib are used.
"""

from __future__ import annotations

import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment" / "src"))

from figure_style import COLOR_LSTM, COLOR_MAMBA, apply_house_style  # noqa: E402

MS_DIR = (
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source"
    / "figures" / "results"
)
PAPER_DIR = ROOT / "experiment" / "figures" / "paper"
STEM = "fig08_seasonal_heatmaps"

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
METRICS = ["NSE", "KGE", "High-flow bias", "Low-flow bias"]
XLABELS = {
    "NSE": "Median NSE",
    "KGE": "Median KGE",
    "High-flow bias": "Relative high-flow bias",
    "Low-flow bias": "Relative low-flow bias",
}


def load_values(path: pathlib.Path) -> dict:
    values = {m: {s: {} for s in SEASONS} for m in METRICS}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metric = row["metric"]
            season = row["season"]
            model = row["model"]
            if metric in values and season in values[metric] and model in ("LSTM", "Mamba"):
                values[metric][season][model] = float(row["value"])
    return values


def main() -> int:
    src_csv = MS_DIR / f"{STEM}_data.csv"
    if not src_csv.is_file():
        src_csv = PAPER_DIR / f"{STEM}_data.csv"
    values = load_values(src_csv)

    apply_house_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), constrained_layout=True)
    y = {season: len(SEASONS) - 1 - i for i, season in enumerate(SEASONS)}

    for ax, metric in zip(axes.flat, METRICS):
        pairs = [(values[metric][s]["LSTM"], values[metric][s]["Mamba"])
                 for s in SEASONS]
        flat = [v for pair in pairs for v in pair]
        lo, hi = min(flat), max(flat)
        span = max(hi - lo, 0.02)
        right = hi + 0.55 * span

        for i, (season, (x_l, x_m)) in enumerate(zip(SEASONS, pairs)):
            yy = y[season]
            if i % 2 == 0:
                ax.axhspan(yy - 0.5, yy + 0.5, color="0.965", zorder=0)
            ax.plot([x_l, x_m], [yy, yy], color="0.62", lw=2.4,
                    solid_capstyle="round", zorder=1)
            ax.scatter([x_l], [yy], s=58, marker="o", color=COLOR_LSTM,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.scatter([x_m], [yy], s=66, marker="^", color=COLOR_MAMBA,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.text(0.985, yy, f"{x_l - x_m:+.3f}",
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.2, color="0.25")

        if "bias" in metric.lower():
            right = max(right, 0.12 * span)
            ax.axvline(0.0, color="0.35", lw=0.9, ls=":", zorder=0)
        ax.set_xlim(lo - 0.10 * span, right)
        ax.set_ylim(-0.55, len(SEASONS) - 0.45)
        ax.set_yticks([y[s] for s in SEASONS])
        ax.set_yticklabels(SEASONS if ax in axes[:, 0] else [])
        if ax not in axes[:, 0]:
            ax.tick_params(axis="y", left=False)
        ax.set_xlabel(XLABELS[metric])
        ax.set_title(f"({chr(ord('a') + METRICS.index(metric))}) {metric}",
                     loc="left")
        ax.grid(axis="x", color="0.85", lw=0.7)
        ax.set_axisbelow(True)

    handles = [
        Line2D([], [], marker="o", ls="", color=COLOR_LSTM, markersize=7,
               markeredgecolor="white", label="LSTM"),
        Line2D([], [], marker="^", ls="", color=COLOR_MAMBA, markersize=7.5,
               markeredgecolor="white", label="Mamba-3"),
        Line2D([], [], color="0.62", lw=2.4, label="Gap (LSTM \u2212 Mamba-3)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.045))

    for out_dir in (PAPER_DIR, MS_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            out = out_dir / f"{STEM}.{suffix}"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            print("saved", out)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
