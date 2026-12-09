"""Rebuild Figure A.4 (peak-event diagnostics) from its plotted-data CSV.

The appendix caption promises four panels: timing error, peak magnitude error,
event-volume error, and extreme-flow detection F1.  The source CSV stores one
row per peak event per model plus six threshold-summary rows, so the figure can
be redrawn without the original prediction bundles.

Design:
- (a) Discrete timing-error histogram (% of events at -3..+3 days)
- (b) & (c) Clean IQR boxplots (5th-95th whiskers, no fliers) for relative
  peak magnitude and event-volume errors
- (d) Grouped F1 bar chart at 90th/95th/99th thresholds
"""

from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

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
    / "figA4_peak_events_data.csv"
)
OUT_DIRS = (
    ROOT / "experiment" / "figures" / "paper",
    ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source" / "figures" / "results",
)

MODELS = ("LSTM", "Mamba")
MODEL_COLORS = {"LSTM": COLOR_LSTM, "Mamba": COLOR_MAMBA}
# CSV keys are "Mamba"; every visible label says Mamba-3, as in the text.
DISPLAY = {"LSTM": "LSTM", "Mamba": "Mamba-3"}

METRICS = (
    ("peak_timing_error_days", "(a) Peak timing error", "Timing error (days)"),
    ("peak_magnitude_error", "(b) Peak magnitude error", "Relative peak error"),
    ("event_volume_error", "(c) Event volume error", "Relative volume error"),
)


def read_csv(path: pathlib.Path):
    """Return event values per model/metric and F1 rows per model/threshold."""
    events = {model: {column: [] for column, _, _ in METRICS} for model in MODELS}
    f1_rows = {model: [] for model in MODELS}

    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record_type = row["record_type"].strip()
            model = row["model"].strip()
            if model not in events:
                continue
            if record_type == "event":
                for column, _, _ in METRICS:
                    text = row[column].strip()
                    if text:
                        events[model][column].append(float(text))
            elif record_type == "threshold_summary":
                f1_rows[model].append(
                    (
                        float(row["threshold_probability"]),
                        float(row["f1"]),
                    )
                )

    for model in MODELS:
        f1_rows[model].sort(key=lambda item: item[0])
    return events, f1_rows


def draw_timing_panel(ax, metric_data, title):
    """Grouped bar chart of discrete peak-timing error (% of events)."""
    days = np.arange(-3, 4, dtype=int)
    width = 0.38

    for offset, model in zip((-width / 2.0, width / 2.0), MODELS):
        values = np.asarray(metric_data[model], dtype=int)
        pcts = [100.0 * np.mean(values == d) for d in days]
        ax.bar(
            days + offset,
            pcts,
            width=width,
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.5,
            label=DISPLAY[model],
            zorder=3,
        )

    ax.set_xticks(days, [f"{d:+d}" if d != 0 else "0" for d in days])
    ax.set_ylim(0, 75)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel("Timing error (days)")
    ax.set_ylabel("Events (%)")
    ax.set_title(title, loc="left", pad=6)
    ax.tick_params(axis="both", length=3, width=0.7, color="#555555")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.grid(axis="x", visible=False)


def draw_box_panel(ax, metric_data, title, ylabel):
    """Clean IQR boxplots with 5th-95th percentile whiskers and no fliers."""
    data = [metric_data[model] for model in MODELS]
    bp = ax.boxplot(
        data,
        positions=[0, 1],
        widths=0.42,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 2.0, "zorder": 4},
        whiskerprops={"color": "#4A4A4A", "linewidth": 1.1, "zorder": 2},
        capprops={"color": "#4A4A4A", "linewidth": 1.1, "zorder": 2},
        boxprops={"linewidth": 0.8},
    )
    for patch, model in zip(bp["boxes"], MODELS):
        patch.set_facecolor(MODEL_COLORS[model])
        patch.set_edgecolor("#333333")
        patch.set_alpha(0.90)
        patch.set_zorder(3)

    ax.axhline(0.0, color="#3A3A3A", linewidth=0.9, linestyle="--", alpha=0.75, zorder=1)
    ax.set_ylim(-1.05, 1.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1], [DISPLAY[m] for m in MODELS])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=6)
    ax.tick_params(axis="both", length=3, width=0.7, color="#555555")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.grid(axis="x", visible=False)


def draw_f1_panel(ax, f1_rows):
    """Grouped bar chart of F1; the caption promises F1 only."""
    thresholds = sorted({threshold for model in MODELS for threshold, _ in f1_rows[model]})
    x = np.arange(len(thresholds), dtype=float)
    width = 0.36

    for offset, model in zip((-width / 2.0, width / 2.0), MODELS):
        lookup = {threshold: value for threshold, value in f1_rows[model]}
        values = [lookup.get(threshold, np.nan) for threshold in thresholds]
        bars = ax.bar(
            x + offset, values, width=width,
            color=MODEL_COLORS[model], edgecolor="white", linewidth=0.5,
            label=DISPLAY[model], zorder=3,
        )
        for bar, value in zip(bars, values):
            if not np.isfinite(value):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.018,
                f"{value:.2f}",
                ha="center", va="bottom", fontsize=7.6,
                color="#2B2B2B",
            )

    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xticks(x, [f"{threshold * 100:.0f}th" for threshold in thresholds])
    ax.set_xlabel("Observed-flow threshold (percentile)")
    ax.set_ylabel("F1 score")
    ax.set_title("(d) Extreme-flow detection F1", loc="left", pad=6)
    ax.tick_params(axis="both", length=3, width=0.7, color="#555555")
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.grid(axis="x", visible=False)


def main() -> None:
    apply_house_style()
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.6,
        "axes.edgecolor": "#4A4A4A",
        "axes.linewidth": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    events, f1_rows = read_csv(CSV_PATH)
    metric_arrays = {
        model: {column: np.asarray(values, dtype=float)
                for column, values in columns.items()}
        for model, columns in events.items()
    }

    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 4.5), constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.08, wspace=0.10, hspace=0.14)

    draw_timing_panel(
        axes[0, 0],
        {m: metric_arrays[m]["peak_timing_error_days"] for m in MODELS},
        "(a) Peak timing error",
    )
    draw_box_panel(
        axes[0, 1],
        {m: metric_arrays[m]["peak_magnitude_error"] for m in MODELS},
        "(b) Peak magnitude error",
        "Relative peak error",
    )
    draw_box_panel(
        axes[1, 0],
        {m: metric_arrays[m]["event_volume_error"] for m in MODELS},
        "(c) Event volume error",
        "Relative volume error",
    )
    draw_f1_panel(axes[1, 1], f1_rows)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 1.04),
        handlelength=1.4, columnspacing=1.8,
    )

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            target = out_dir / f"figA4_peak_events.{suffix}"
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
