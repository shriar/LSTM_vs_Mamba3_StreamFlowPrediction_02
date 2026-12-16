"""Basin controls on the LSTM vs Mamba-3 skill gap (Tier 1, five seeds).

Question: the Tier-1 comparison shows a median NSE gap of about 0.026 in favour
of the LSTM. Is that gap uniform across the 671 CAMELS basins, or does it
concentrate in a recognisable hydrological regime?

Method
------
* Per basin, average NSE and KGE over the five seeds of each model, then form
  dNSE = mean(NSE_lstm) - mean(NSE_mamba3).  A positive value means the LSTM
  scores higher.
* Join the CAMELS v2.0 attributes (climate, hydrology, topography, soil,
  vegetation, geology) on the zero-padded gauge id.
* Screen every numeric attribute with Spearman rank correlation against dNSE.
  Rank statistics are used because two Mamba-3 basins collapse (NSE far below
  zero) and would otherwise dominate a Pearson correlation or a mean.
* Benjamini-Hochberg false-discovery control across the attribute screen.
* Spatial block bootstrap (4 degree blocks, 2000 resamples) for every retained
  attribute, because neighbouring basins share climate and are not independent.
* Scale-free sensitivity check: log[(1 - NSE_mamba) / (1 - NSE_lstm)], which
  removes the NSE ceiling (NSE <= 1) that mechanically shrinks absolute gaps in
  already skillful basins.  Reported for basins with 0 < NSE < 0.999.
* Robustness subsets: drop the basins where either model scores below zero, and
  keep only basins where both models exceed 0.5.
* Tercile tables for the attributes that matter, with the win share and a
  bootstrap interval for the median.

This is an association analysis.  It does not identify a causal mechanism, and
the text must not claim one.

Run from the experiment directory:

    python -m streamflow_benchmark.analysis.analyze_basin_controls
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from streamflow_benchmark.figures.figure_style import COLOR_GREY, COLOR_LSTM, apply_house_style
from streamflow_benchmark.core.paths import DATA_DIR, FIGURES_DIR, RESULTS_DIR

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
TEST_DIR = RESULTS_DIR / "test"
ATTR_DIR = DATA_DIR / "camels_attributes_v2.0"
OUT_DIR = RESULTS_DIR / "basin_controls"
FIG_DIR = FIGURES_DIR / "other"

SEEDS = range(1, 6)
MODEL_RUNS = {
    "lstm": [TEST_DIR / f"lstm_T1_L1_Seed{s}" / "basin_test_metrics.csv" for s in SEEDS],
    "mamba3": [TEST_DIR / f"mamba3_T1_L3_Seed{s}" / "basin_test_metrics.csv" for s in SEEDS],
}
METRICS = ("NSE", "KGE", "Corr", "Bias", "FHV", "FLV", "AFHV", "AFLV")
ATTR_FILES = ("clim", "hydro", "topo", "vege", "soil", "geol")

BLOCK_DEG = 4
N_BOOT = 2000
RNG_SEED = 20261203

# Attributes shown in the figure and the tercile table.
KEY_ATTRS = (
    "runoff_ratio",
    "q95",
    "p_seasonality",
    "aridity",
    "max_water_content",
    "soil_depth_pelletier",
    "baseflow_index",
    "frac_snow",
)
LABELS = {
    "runoff_ratio": "Runoff ratio",
    "q95": "High-flow quantile (q95)",
    "p_seasonality": "Precipitation seasonality",
    "aridity": "Aridity index",
    "max_water_content": "Maximum soil water content",
    "soil_depth_pelletier": "Soil depth",
    "baseflow_index": "Baseflow index",
    "frac_snow": "Snow fraction",
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_seed_mean(paths: list[Path], metric: str) -> pd.Series:
    """Basin-level mean of one metric across the seed runs."""
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, dtype={"gauge_id": str})
        df["gauge_id"] = df["gauge_id"].str.zfill(8)
        if metric not in df.columns:
            raise KeyError(f"{metric} missing from {path}")
        frames.append(df.set_index("gauge_id")[metric].rename(path.parent.name))
    return pd.concat(frames, axis=1).mean(axis=1)


def load_attributes() -> pd.DataFrame:
    merged = None
    for name in ATTR_FILES:
        path = ATTR_DIR / f"camels_{name}.txt"
        df = pd.read_csv(path, sep=";", dtype={"gauge_id": str}, na_values=["NA"])
        df["gauge_id"] = df["gauge_id"].str.zfill(8)
        df = df.set_index("gauge_id")
        merged = df if merged is None else merged.join(
            df, how="outer", suffixes=("", f"_{name}"))
    return merged


def build_panel() -> pd.DataFrame:
    panel = pd.DataFrame({f"{m.lower()}_{metric.lower()}":
                          load_seed_mean(paths, metric)
                          for m, paths in MODEL_RUNS.items()
                          for metric in METRICS})
    panel["dnse"] = panel["lstm_nse"] - panel["mamba3_nse"]
    panel["dkge"] = panel["lstm_kge"] - panel["mamba3_kge"]
    panel["mean_nse"] = panel[["lstm_nse", "mamba3_nse"]].mean(axis=1)

    # Scale-free error ratio; undefined when either NSE is outside (0, 1).
    ok = ((panel["lstm_nse"] > 0) & (panel["lstm_nse"] < 0.999) &
          (panel["mamba3_nse"] > 0) & (panel["mamba3_nse"] < 0.999))
    panel["log_error_ratio"] = np.nan
    panel.loc[ok, "log_error_ratio"] = np.log(
        (1.0 - panel.loc[ok, "mamba3_nse"]) / (1.0 - panel.loc[ok, "lstm_nse"])
    )

    panel = panel.join(load_attributes(), how="left")
    panel["block"] = (np.floor(panel["gauge_lat"] / BLOCK_DEG).astype("Int64").astype(str)
                      + "_" +
                      np.floor(panel["gauge_lon"] / BLOCK_DEG).astype("Int64").astype(str))
    return panel


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    n = len(pvalues)
    q = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        running = min(running, ranked[i] * n / (i + 1))
        q[i] = running
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def partial_spearman(x: pd.Series, y: pd.Series, z: pd.Series) -> tuple[float, int]:
    """Rank partial correlation of x and y given z."""
    frame = pd.concat([x, y, z], axis=1, keys=["x", "y", "z"]).dropna()
    rx, ry, rz = (frame[c].rank() for c in ("x", "y", "z"))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1]), int(len(frame))


def block_bootstrap_rho(panel: pd.DataFrame, attr: str, target: str = "dnse",
                        n_boot: int = N_BOOT, seed: int = RNG_SEED) -> tuple[float, float]:
    """Percentile interval for Spearman rho, resampling 4 degree blocks."""
    frame = panel[[target, attr, "block"]].dropna()
    if len(frame) < 100:
        return (np.nan, np.nan)
    groups = {b: g[[target, attr]].dropna() for b, g in frame.groupby("block")}
    blocks = list(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        sample = pd.concat([groups[b] for b in pick], ignore_index=True)
        if len(sample) < 50:
            continue
        values.append(spearmanr(sample[target], sample[attr]).statistic)
    if not values:
        return (np.nan, np.nan)
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def median_interval(values: pd.Series, n_boot: int = N_BOOT,
                    seed: int = RNG_SEED) -> tuple[float, float]:
    values = np.asarray(values.dropna())
    if len(values) < 10:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
    medians = np.median(draws, axis=1)
    return tuple(float(v) for v in np.percentile(medians, [2.5, 97.5]))


def screen(panel: pd.DataFrame, target: str = "dnse") -> pd.DataFrame:
    numeric = panel.select_dtypes(include=[np.number]).columns
    excluded = set()
    for prefix in ("lstm_", "mamba3_"):
        excluded.update(c for c in numeric if c.startswith(prefix))
    excluded.update({"dnse", "dkge", "mean_nse", "log_error_ratio"})
    attrs = [c for c in numeric if c not in excluded]

    full = panel
    skillful = panel[(panel["lstm_nse"] > 0.5) & (panel["mamba3_nse"] > 0.5)]
    no_fail = panel[(panel["lstm_nse"] > 0) & (panel["mamba3_nse"] > 0)]

    rows = []
    for attr in attrs:
        base = full[[target, attr]].dropna()
        if len(base) < 100:
            continue
        rho, p = spearmanr(base[target], base[attr])
        row = {"attribute": attr, "n": len(base), "rho": float(rho), "p": float(p)}
        for name, subset in (("no_failure", no_fail), ("skillful", skillful)):
            sub = subset[[target, attr]].dropna()
            row[f"rho_{name}"] = (float(spearmanr(sub[target], sub[attr]).statistic)
                                  if len(sub) >= 80 else np.nan)
        row["rho_partial_mean_nse"], _ = partial_spearman(
            full[target], full[attr], full["mean_nse"])
        row["rho_with_mean_nse"] = float(
            spearmanr(full[["mean_nse", attr]].dropna()["mean_nse"],
                      full[["mean_nse", attr]].dropna()[attr]).statistic)
        scale_free = full[["log_error_ratio", attr]].dropna()
        row["rho_log_error_ratio"] = (
            float(spearmanr(scale_free["log_error_ratio"], scale_free[attr]).statistic)
            if len(scale_free) >= 100 else np.nan)
        row["ci_low"], row["ci_high"] = block_bootstrap_rho(full, attr, target)
        rows.append(row)

    result = pd.DataFrame(rows)
    result["q"] = bh_fdr(result["p"].to_numpy())
    result["signif_block_ci"] = (result["ci_low"] > 0) | (result["ci_high"] < 0)
    return result.sort_values("rho", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def terciles(panel: pd.DataFrame, attr: str) -> pd.DataFrame:
    frame = panel[["dnse", attr]].dropna().copy()
    frame["bin"] = pd.qcut(frame[attr].rank(method="first"), 3,
                           labels=["low", "mid", "high"])
    rows = []
    for label, group in frame.groupby("bin", observed=True):
        lo, hi = median_interval(group["dnse"])
        rows.append({
            "attribute": attr,
            "bin": str(label),
            "n": len(group),
            "median_dnse": float(group["dnse"].median()),
            "q25": float(group["dnse"].quantile(0.25)),
            "q75": float(group["dnse"].quantile(0.75)),
            "median_ci_low": lo,
            "median_ci_high": hi,
            "win_share": float((group["dnse"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def flow_regime(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for component in ("corr", "bias", "fhv", "afhv"):
        lstm = panel[f"lstm_{component}"]
        mamba = panel[f"mamba3_{component}"]
        delta = lstm - mamba
        frame = pd.concat([panel["dnse"], delta], axis=1).dropna()
        rows.append({
            "component": component,
            "lstm_mean": float(lstm.mean()),
            "mamba3_mean": float(mamba.mean()),
            "delta_mean": float(delta.mean()),
            "delta_median": float(delta.median()),
            "rho_with_dnse": float(spearmanr(frame.iloc[:, 0], frame.iloc[:, 1]).statistic),
            "n": len(frame),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def make_figure(panel: pd.DataFrame, terc: pd.DataFrame, screen_df: pd.DataFrame) -> None:
    """Three-panel summary: two tercile profiles and the attribute screen.

    ``panel`` is unused here; it stays in the signature so ``main`` can keep one
    call site.  The figure is also reproducible from the saved tables through
    ``remake_fig10_from_csv.py``.
    """
    apply_house_style()
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    })
    fig = plt.figure(figsize=(7.2, 3.55))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.08))
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panels = (
        ("runoff_ratio", "(a) Runoff ratio", ax_a),
        ("p_seasonality", "(b) Precipitation seasonality", ax_b),
    )
    for k, (attr, tag, ax) in enumerate(panels):
        sub = terc[terc["attribute"] == attr].reset_index(drop=True)
        x = np.arange(len(sub))
        med = sub["median_dnse"].to_numpy()
        lo = med - sub["median_ci_low"].to_numpy()
        hi = sub["median_ci_high"].to_numpy() - med
        ax.errorbar(x, med, yerr=np.vstack([lo, hi]), fmt="o",
                    color=COLOR_LSTM, ecolor=COLOR_LSTM, capsize=3.5,
                    ms=5, lw=1.1, zorder=3)
        for xi, share in zip(x, sub["win_share"]):
            ax.annotate(f"{100 * share:.0f}%", (xi, med[xi]),
                        textcoords="offset points", xytext=(11, 0),
                        ha="left", va="center", fontsize=7, color="0.4")
        top = float(sub["median_ci_high"].max())
        bottom = float(min(sub["median_ci_low"].min(), 0.0))
        span = top - bottom
        ax.set_ylim(bottom - 0.10 * span, top + 0.14 * span)
        ax.set_xlim(-0.35, 2.6)
        ax.set_xticks(x)
        ax.set_xticklabels(["Low", "Mid", "High"])
        ax.set_title(tag, loc="left", fontsize=8.5, pad=5)
        ax.axhline(0, color="0.6", lw=0.7, zorder=0)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        if k == 0:
            ax.set_ylabel(r"Median $\Delta$NSE")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.tick_params(axis="x", length=0, pad=4)

    ax = ax_c
    sub = screen_df[screen_df["attribute"].isin(KEY_ATTRS)].copy()
    sub["absrho"] = sub["rho"].abs()
    sub = sub.sort_values("absrho", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub))
    for yi, row in sub.iterrows():
        sig = bool(row["signif_block_ci"])
        colour = COLOR_LSTM if sig else COLOR_GREY
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi],
                color=colour, lw=1.1, zorder=2)
        ax.plot(row["rho"], yi, "o", ms=4.4, mew=1.0, mec=colour,
                mfc=colour if sig else "white", zorder=3)
    ax.axvline(0, color="0.45", lw=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(a, a) for a in sub["attribute"]],
                       fontsize=7.5)
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.set_xlim(-0.46, 0.46)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    ax.set_xlabel(r"Spearman $\rho$ with $\Delta$NSE")
    ax.set_title("(c) Attribute screen", loc="left", fontsize=8.5, pad=5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7.5)

    handles = [
        Line2D([], [], ls="", marker="o", ms=4.4, mfc=COLOR_LSTM,
               mec=COLOR_LSTM, label="CI excludes 0"),
        Line2D([], [], ls="", marker="o", ms=4.4, mfc="white",
               mec=COLOR_GREY, label="CI spans 0"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.5,
              frameon=False, handletextpad=0.35, borderaxespad=0.2)

    fig.subplots_adjust(left=0.085, right=0.995, top=0.93, bottom=0.13,
                        wspace=0.22, hspace=0.62)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig10_basin_controls.{suffix}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_panel()

    corr = screen(panel, "dnse")
    corr.to_csv(OUT_DIR / "basin_controls_correlations.csv", index=False)

    terc = pd.concat([terciles(panel, a) for a in KEY_ATTRS], ignore_index=True)
    terc.to_csv(OUT_DIR / "basin_controls_terciles.csv", index=False)

    regime = flow_regime(panel)
    regime.to_csv(OUT_DIR / "basin_controls_flow_regime.csv", index=False)

    keep = ["lstm_nse", "mamba3_nse", "dnse", "dkge", "mean_nse",
            "log_error_ratio", "block", *KEY_ATTRS]
    panel[keep].to_csv(OUT_DIR / "basin_controls_merged.csv")

    headline = pd.read_csv(RESULTS_DIR / "stats_headline.csv")
    headline_row = headline[(headline["tier"] == 1) &
                            (headline["metric"] == "NSE")].iloc[0]
    summary = {
        "n_basins": int(panel["dnse"].notna().sum()),
        "seeds": list(SEEDS),
        "median_basin_dnse": float(panel["dnse"].median()),
        "reported_delta_medians": float(headline_row["delta_medians"]),
        "mean_dnse": float(panel["dnse"].mean()),
        "win_share": float((panel["dnse"] > 0).mean()),
        "n_negative_nse_lstm": int((panel["lstm_nse"] < 0).sum()),
        "n_negative_nse_mamba3": int((panel["mamba3_nse"] < 0).sum()),
        "log_error_ratio_n": int(panel["log_error_ratio"].notna().sum()),
        "significant_block_ci": corr.loc[corr["signif_block_ci"], "attribute"].tolist(),
        "null_block_ci": corr.loc[~corr["signif_block_ci"], "attribute"].tolist(),
    }
    (OUT_DIR / "basin_controls_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    make_figure(panel, terc, corr)

    print("basin-controls analysis complete")
    print(json.dumps(summary, indent=2))
    print("\ntop attributes by |rho|:")
    print(corr.head(12).to_string(index=False))
    print("\nflow-regime components:")
    print(regime.to_string(index=False))
    print(f"\nwrote {OUT_DIR}")
    print(f"wrote {FIG_DIR / 'fig10_basin_controls.pdf'}")


if __name__ == "__main__":
    main()
