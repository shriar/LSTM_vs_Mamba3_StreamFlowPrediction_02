"""Rebuild Appendix Figure A.2 (flow-duration curves and relative error).

Reads ``figA2_flow_duration_data.csv`` and draws a clean two-panel figure:
- (a) Median FDCs for Observed, LSTM, and Mamba-3, with a light grey
  10th-90th percentile band for Observed only (avoiding overlapping ribbons).
- (b) Median relative FDC error ((model - observed) / observed) zoomed to
  the median-curve range so the mid-to-low flow difference is clearly visible.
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
from figure_style import COLOR_LSTM, COLOR_MAMBA, COLOR_OBS, DPI_PNG, apply_house_style

ROOT = pathlib.Path(__file__).resolve().parents[2]
CSV_PATH = (
    ROOT
    / "Writing"
    / "Manuscript_Rewrite"
    / "05_LaTeX_Source"
    / "figures"
    / "results"
    / "figA2_flow_duration_data.csv"
)
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results",
)


def read_csv(path: pathlib.Path):
    fdc = defaultdict(lambda: {"p": [], "med": [], "q10": [], "q90": []})
    rel = defaultdict(lambda: {"p": [], "med": []})

    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            panel = row["panel"].strip()
            model = row["model"].strip()
            p = float(row["exceedance_probability"])
            if panel == "fdc":
                fdc[model]["p"].append(p)
                fdc[model]["med"].append(float(row["median_discharge_m3s"]))
                fdc[model]["q10"].append(float(row["q10_discharge_m3s"]))
                fdc[model]["q90"].append(float(row["q90_discharge_m3s"]))
            elif panel == "relative_error":
                rel[model]["p"].append(p)
                rel[model]["med"].append(float(row["median_relative_error"]))

    return fdc, rel


def main() -> None:
    apply_house_style()
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.4,
        "axes.edgecolor": "#4A4A4A",
        "axes.linewidth": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fdc, rel = read_csv(CSV_PATH)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.06, wspace=0.10)

    # Panel (a): FDCs
    obs = fdc["Observed"]
    ax1.fill_between(
        obs["p"], obs["q10"], obs["q90"],
        color="#BDBDBD", alpha=0.25, linewidth=0,
        label="Observed (10th–90th pct)", zorder=1,
    )
    ax1.plot(
        obs["p"], obs["med"],
        color=COLOR_OBS, linewidth=1.8, linestyle="--",
        label="Observed (median)", zorder=4,
    )
    ax1.plot(
        fdc["LSTM"]["p"], fdc["LSTM"]["med"],
        color=COLOR_LSTM, linewidth=1.8, label="LSTM", zorder=3,
    )
    ax1.plot(
        fdc["Mamba"]["p"], fdc["Mamba"]["med"],
        color=COLOR_MAMBA, linewidth=1.8, label="Mamba-3", zorder=3,
    )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-3, 1.0)
    ax1.set_ylim(1e-2, 1e3)
    ax1.set_xlabel("Exceedance probability")
    ax1.set_ylabel(r"Discharge ($\mathrm{m^3\,s^{-1}}$)")
    ax1.set_title("(a) Flow-duration curves", loc="left", pad=6)
    ax1.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax1.legend(loc="lower left", frameon=False, handlelength=1.6)
    ax1.text(0.03, 0.94, "High flow", transform=ax1.transAxes,
             fontsize=7.5, color="#666666", va="top")
    ax1.text(0.97, 0.94, "Low flow", transform=ax1.transAxes,
             fontsize=7.5, color="#666666", va="top", ha="right")

    # Panel (b): Median relative error
    ax2.axhline(0.0, color="#3A3A3A", linewidth=0.9, linestyle="--", alpha=0.75, zorder=1)
    ax2.plot(
        rel["LSTM"]["p"], rel["LSTM"]["med"],
        color=COLOR_LSTM, linewidth=1.8, label="LSTM", zorder=3,
    )
    ax2.plot(
        rel["Mamba"]["p"], rel["Mamba"]["med"],
        color=COLOR_MAMBA, linewidth=1.8, label="Mamba-3", zorder=3,
    )

    ax2.set_xscale("log")
    ax2.set_xlim(1e-3, 1.0)
    ax2.set_ylim(-0.25, 1.05)
    ax2.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Exceedance probability")
    ax2.set_ylabel("Median relative error")
    ax2.set_title("(b) Median relative FDC error", loc="left", pad=6)
    ax2.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax2.legend(loc="upper left", frameon=False, handlelength=1.6)
    ax2.text(0.03, 0.05, "High flow", transform=ax2.transAxes,
             fontsize=7.5, color="#666666", va="bottom")
    ax2.text(0.97, 0.05, "Low flow", transform=ax2.transAxes,
             fontsize=7.5, color="#666666", va="bottom", ha="right")

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out_dir / f"figA2_flow_duration.{suffix}"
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
