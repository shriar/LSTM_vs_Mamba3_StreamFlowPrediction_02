"""Rebuild Appendix Figure A.1 (hydrological signature distributions).

The plotted values live in ``figA1_signatures_data.csv`` as long-form rows of
``model,metric,value``.  This script reads that file with the standard-library
``csv`` module (pandas is not needed), keeps all 671 basins per model, and draws
a clean 2 x 3 panel comparison using IQR boxplots (LSTM blue, Mamba-3 orange)
with 5th-95th percentile whiskers and white median lines (no fliers).

FLV is shown on a signed log10(1 + |v|) scale because its raw range spans
several orders of magnitude.  PNG and PDF are written to both the experiment
and manuscript figure directories.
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
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedFormatter, FixedLocator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figure_style import COLOR_LSTM, COLOR_MAMBA, apply_house_style  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_CSV = (
    ROOT
    / "Writing"
    / "Manuscript_Rewrite"
    / "05_LaTeX_Source"
    / "figures"
    / "results"
    / "figA1_signatures_data.csv"
)
OUT_DIRS = [
    ROOT / "experiment" / "figures" / "paper",
    ROOT
    / "Writing"
    / "Manuscript_Rewrite"
    / "05_LaTeX_Source"
    / "figures"
    / "results",
]

# metric, panel title, scale, display limits, y ticks, reference line
PANELS = [
    ("NSE", "(a) NSE", "linear", (-0.05, 1.00), [0.0, 0.25, 0.5, 0.75, 1.0], None),
    ("KGE", "(b) KGE", "linear", (-0.05, 1.00), [0.0, 0.25, 0.5, 0.75, 1.0], None),
    ("r", r"(c) $r$", "linear", (0.58, 1.00), [0.6, 0.7, 0.8, 0.9, 1.0], None),
    ("beta", r"(d) $\beta$", "linear", (0.65, 1.95), [0.75, 1.0, 1.25, 1.5, 1.75], 1.0),
    ("FHV", "(e) FHV", "linear", (-42.0, 42.0), [-40, -20, 0, 20, 40], 0.0),
    ("FLV", "(f) FLV", "signedlog", (-3.2, 4.3), None, 0.0),
]

MODEL_ORDER = ["LSTM", "Mamba"]
COLORS = {"LSTM": COLOR_LSTM, "Mamba": COLOR_MAMBA}
XPOS = [1.0, 2.0]


def signed_log(values):
    """Order-preserving compression: sign(v) * log10(1 + |v|)."""
    v = np.asarray(values, dtype=float)
    return np.sign(v) * np.log10(1.0 + np.abs(v))


def read_data(path):
    values = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            values[(row["metric"].strip(), row["model"].strip())].append(
                float(row["value"])
            )
    return values


def transform(values, scale):
    return signed_log(values) if scale == "signedlog" else np.asarray(values, float)


def draw_box_panel(ax, raw, scale):
    """Clean IQR boxplots with 5th-95th percentile whiskers and white median."""
    data = [transform(raw[m], scale) for m in MODEL_ORDER]
    bp = ax.boxplot(
        data,
        positions=XPOS,
        widths=0.44,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.9, "zorder": 4},
        whiskerprops={"color": "#4A4A4A", "linewidth": 1.0, "zorder": 2},
        capprops={"color": "#4A4A4A", "linewidth": 1.0, "zorder": 2},
        boxprops={"linewidth": 0.75},
    )
    for patch, model in zip(bp["boxes"], MODEL_ORDER):
        patch.set_facecolor(COLORS[model])
        patch.set_edgecolor("#333333")
        patch.set_alpha(0.90)
        patch.set_zorder(3)


def flv_ticks():
    locs = [-2, 0, 2, 4]
    labels = [
        r"$-10^{2}$",
        r"$0$",
        r"$10^{2}$",
        r"$10^{4}$",
    ]
    return locs, labels


def main():
    apply_house_style()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 8.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 0.6,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "grid.color": "#B8B8B8",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "mathtext.fontset": "stix",
        }
    )

    data = read_data(DATA_CSV)
    missing = [
        (metric, model)
        for metric, *_ in PANELS
        for model in MODEL_ORDER
        if not data[(metric, model)]
    ]
    if missing:
        raise SystemExit(f"missing data for: {missing}")

    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.3))
    axes = axes.ravel()

    for ax, (metric, title, scale, (lo, hi), ticks, ref) in zip(axes, PANELS):
        raw = {model: np.asarray(data[(metric, model)], dtype=float)
               for model in MODEL_ORDER}

        if ref is not None:
            ax.axhline(ref, color="#3A3A3A", linewidth=0.85, linestyle="--", alpha=0.7, zorder=1)

        draw_box_panel(ax, raw, scale)

        ax.set_xlim(0.45, 2.55)
        ax.set_ylim(lo, hi)
        if ticks is not None:
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        else:
            locs, labels = flv_ticks()
            ax.yaxis.set_major_locator(FixedLocator(locs))
            ax.yaxis.set_major_formatter(FixedFormatter(labels))

        ax.set_xticks(XPOS)
        ax.set_xticklabels(["LSTM", "Mamba-3"], fontsize=8.8)
        ax.tick_params(axis="x", length=0, pad=3.5, colors="#2B2B2B")
        ax.tick_params(axis="y", length=2.4, width=0.6, colors="#333333", pad=2.5)
        ax.grid(axis="y", which="major")
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#444444")
            ax.spines[spine].set_linewidth(0.6)

        ax.set_title(title, loc="left", fontsize=11, pad=5.5, color="#1F1F1F")

    fig.subplots_adjust(
        left=0.070, right=0.988, bottom=0.080, top=0.930,
        wspace=0.285, hspace=0.380,
    )

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            target = out_dir / f"figA1_signatures{suffix}"
            fig.savefig(
                target,
                dpi=300 if suffix == ".png" else None,
                bbox_inches="tight",
                pad_inches=0.03,
            )
            print(f"saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
