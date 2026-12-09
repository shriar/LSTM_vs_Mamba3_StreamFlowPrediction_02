"""Rebuild Figures 3, 5, and 6 from their plotted-data CSVs with the house theme."""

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
from figure_style import COLOR_BEST, COLOR_LSTM, COLOR_MAMBA, DPI_PNG, apply_house_style

ROOT = pathlib.Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results"
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    CSV_DIR,
)


def _save(fig: plt.Figure, stem: str) -> None:
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out_dir / f"{stem}.{suffix}"
            fig.savefig(
                target,
                dpi=DPI_PNG if suffix == "png" else None,
                bbox_inches="tight",
                facecolor="white",
            )
            print(f"saved {target}")
    plt.close(fig)


def rebuild_fig03() -> None:
    data = defaultdict(lambda: {"x": [], "y": []})
    with (CSV_DIR / "fig03_ecdf_data.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            data[(row["metric"].strip(), row["model"].strip())]["x"].append(float(row["value"]))
            data[(row["metric"].strip(), row["model"].strip())]["y"].append(float(row["ecdf"]))

    specs = [
        ("NSE", "(a) NSE", "NSE", (-0.5, 1.0)),
        ("KGE", "(b) KGE", "KGE", (-0.5, 1.0)),
        ("FHV", "(c) High-flow bias (FHV, %)", "FHV (%)", (-60.0, 60.0)),
        ("FLV", "(d) Low-flow bias (FLV, %)", "FLV (%)", (-200.0, 500.0)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8), constrained_layout=True)
    for ax, (metric, title, xlabel, xlim) in zip(axes.flat, specs):
        for model, label, color, ls in (
            ("LSTM", "LSTM", COLOR_LSTM, "-"),
            ("Mamba", "Mamba-3", COLOR_MAMBA, "-"),
        ):
            x = np.asarray(data[(metric, model)]["x"], dtype=float)
            y = np.asarray(data[(metric, model)]["y"], dtype=float)
            ax.plot(x, y, color=color, ls=ls, lw=1.8, label=label)
        if metric in ("FHV", "FLV"):
            ax.axvline(0.0, color="#3A3A3A", lw=0.85, ls="--", alpha=0.7)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Cumulative fraction")
        ax.grid(True, alpha=0.22, lw=0.6)
        ax.legend(frameon=False, loc="upper left")
    _save(fig, "fig03_ecdf")


def rebuild_fig05() -> None:
    tiers, lstm_s, mamba_s, ratios = [], [], [], []
    with (CSV_DIR / "fig05_training_time_data.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tiers.append(int(float(row["tier"])))
            lstm_s.append(float(row["lstm_seconds"]))
            mamba_s.append(float(row["mamba_seconds"]))
            ratios.append(float(row["ratio"]))

    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    x = np.arange(len(tiers))
    ax.bar(x - 0.19, lstm_s, width=0.38, color=COLOR_LSTM, edgecolor="white", lw=0.5, label="LSTM")
    ax.bar(x + 0.19, mamba_s, width=0.38, color=COLOR_MAMBA, edgecolor="white", lw=0.5, label="Mamba-3")
    for xi, ratio, ms in zip(x, ratios, mamba_s):
        ax.text(xi + 0.19, ms + 4.5, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(x, [f"Tier {t}" for t in tiers])
    ax.set_ylim(0, max(mamba_s) * 1.15)
    ax.set_ylabel("Seconds per epoch (671 basins)")
    ax.set_title("Training cost of the matched pair per tier", loc="left", pad=6)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "fig05_training_time")


def rebuild_fig06() -> None:
    curves = defaultdict(lambda: defaultdict(list))
    with (CSV_DIR / "fig06_learning_curves_data.csv").open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            m = row["model"].strip().lower()
            for k in ("epoch", "median_loss", "q25_loss", "q75_loss", "median_nse", "q25_nse", "q75_nse", "median_kge", "q25_kge", "q75_kge"):
                curves[m][k].append(float(row[k]))

    specs = [
        ("(a) Training loss (normalised)", "median_loss", "q25_loss", "q75_loss", r"Loss / Loss$_0$"),
        ("(b) Median validation NSE", "median_nse", "q25_nse", "q75_nse", "NSE"),
        ("(c) Median validation KGE", "median_kge", "q25_kge", "q75_kge", "KGE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), constrained_layout=True)
    for ax, (title, med, q25, q75, ylabel) in zip(axes, specs):
        for m, label, color in (("lstm", "LSTM", COLOR_LSTM), ("mamba3", "Mamba-3", COLOR_MAMBA)):
            ep = np.asarray(curves[m]["epoch"])
            ax.fill_between(ep, curves[m][q25], curves[m][q75], color=color, alpha=0.18, lw=0)
            ax.plot(ep, curves[m][med], color=color, lw=1.8, label=label)
        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.22, lw=0.6)
        ax.legend(frameon=False)
    axes[0].set_ylim(0)
    _save(fig, "fig06_learning_curves")


def main() -> None:
    apply_house_style()
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#4A4A4A",
        "axes.linewidth": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })
    rebuild_fig03()
    rebuild_fig05()
    rebuild_fig06()


if __name__ == "__main__":
    main()
