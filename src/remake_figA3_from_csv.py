"""Rebuild Appendix Figure A.3 (median signed residual vs observed discharge).

Reads ``figA3_residual_diagnostics_data.csv`` and plots the binned median
signed residual (simulated - observed) for LSTM and Mamba-3 without the
obscuring 100k-point scatter cloud or shaded background bands.
"""

from __future__ import annotations

import csv
import pathlib
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figure_style import COLOR_LSTM, COLOR_MAMBA, DPI_PNG, apply_house_style

ROOT = pathlib.Path(__file__).resolve().parents[2]
CSV_PATH = (
    ROOT
    / "Writing"
    / "Manuscript_Rewrite"
    / "05_LaTeX_Source"
    / "figures"
    / "results"
    / "figA3_residual_diagnostics_data.csv"
)
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results",
)


def read_csv(path: pathlib.Path):
    curves = defaultdict(lambda: {"x": [], "y": []})
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            model = row["model"].strip()
            curves[model]["x"].append(float(row["flow_center_m3s"]))
            curves[model]["y"].append(float(row["median_signed_residual_m3s"]))
    return curves


def main() -> None:
    apply_house_style()
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#4A4A4A",
        "axes.linewidth": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    curves = read_csv(CSV_PATH)

    fig, ax = plt.subplots(figsize=(5.4, 3.3), constrained_layout=True)

    ax.axhline(0.0, color="#3A3A3A", linewidth=0.9, linestyle="--", alpha=0.8, zorder=1)

    for model, label, color in (
        ("LSTM", "LSTM", COLOR_LSTM),
        ("Mamba", "Mamba-3", COLOR_MAMBA),
    ):
        x = np.asarray(curves[model]["x"], dtype=float)
        y = np.asarray(curves[model]["y"], dtype=float)
        ax.plot(
            x, y,
            color=color, linewidth=1.9, marker="o", markersize=3.2,
            label=label, zorder=3,
        )

    ax.set_xscale("log")
    ax.set_xlim(3e-4, 3e3)
    ax.set_ylim(-24.0, 3.0)
    ax.set_yticks([-20, -15, -10, -5, 0])
    ax.set_xlabel(r"Observed discharge ($\mathrm{m^3\,s^{-1}}$)")
    ax.set_ylabel(r"Median residual: sim $-$ obs ($\mathrm{m^3\,s^{-1}}$)")
    ax.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax.legend(loc="lower left", frameon=False, handlelength=1.6)

    ax.text(0.03, 0.94, "Low observed flow", transform=ax.transAxes,
            fontsize=7.8, color="#666666", va="top")
    ax.text(0.97, 0.94, "High observed flow", transform=ax.transAxes,
            fontsize=7.8, color="#666666", va="top", ha="right")

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out_dir / f"figA3_residual_diagnostics.{suffix}"
            fig.savefig(
                target,
                dpi=DPI_PNG if suffix == "png" else None,
                bbox_inches="tight",
                facecolor="white",
            )
            print(f"saved {target}")

    plt.close(fig)


if __name__ == "__main__":
    main()
