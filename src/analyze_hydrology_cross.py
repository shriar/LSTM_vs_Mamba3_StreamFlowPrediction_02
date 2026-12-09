"""Cross-analysis linking basin controls to appendix diagnostics (Tier 1).

Question: where the five-seed NSE gap grows (dry, strongly seasonal basins),
which error signatures grow with it?  This script joins three evidence layers
on gauge id and reports rank associations only.  Nothing here manipulates a
state or a forcing, so the results describe how errors co-vary across basins;
they do not identify a cause.

Layers
------
1. Basin controls panel (five-seed means): dnse and CAMELS attributes from
   ``results/basin_controls/basin_controls_merged.csv``.
2. Seed-1 signature metrics (the pair behind Figures A1-A4):
   ``results/test/<cell>/basin_test_metrics.csv`` for the LSTM 1L and Mamba-3
   3L Seed 1 runs.
3. Peak-event records from ``figA4_peak_events_data.csv``, aggregated per basin.
4. Aggregated flow-duration (Figure A2) and residual (Figure A3) curves,
   summarised in flow bands; these carry no basin id, so they stay aggregate.
5. State replay recordings (20-basin validation panel, Seeds 1-3):
   Mamba-3 ``delta_mean`` per day and LSTM forget-gate means per day.

Outputs: ``results/basin_controls/hydrology_cross_summary.json`` plus rows in
``hydrology_cross.csv``.  Run from the experiment directory:

    uv run --no-project --with pandas --with scipy --with numpy python src/analyze_hydrology_cross.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from paths import DATA_DIR, RESULTS_DIR

ROOT = Path(__file__).resolve().parents[2]
BC_DIR = RESULTS_DIR / "basin_controls"
TEST_DIR = RESULTS_DIR / "test"
MECH_DIR = RESULTS_DIR / "mechanism"
FIG_SRC = (ROOT / "Writing" / "Manuscript_Rewrite" / "05_LaTeX_Source"
           / "figures" / "results")

ROWS: list[dict] = []


def rho(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    frame = pd.concat([x, y], axis=1).dropna()
    if len(frame) < 10:
        return float("nan"), int(len(frame))
    return float(spearmanr(frame.iloc[:, 0], frame.iloc[:, 1]).statistic), int(len(frame))


def add(layer: str, variable: str, value_rho: float, n: int, detail: str = "") -> None:
    ROWS.append({"layer": layer, "variable": variable, "rho": value_rho,
                 "n": n, "detail": detail})


def zfill8(s: pd.Series) -> pd.Series:
    return s.astype(str).str.zfill(8)


# --------------------------------------------------------------------------
# Layer 1+2: basin controls joined to Seed-1 signatures
# --------------------------------------------------------------------------
def load_seed1(cell: str) -> pd.DataFrame:
    df = pd.read_csv(TEST_DIR / cell / "basin_test_metrics.csv",
                     dtype={"gauge_id": str})
    df["gauge_id"] = zfill8(df["gauge_id"])
    return df.set_index("gauge_id")


def signature_analysis(panel: pd.DataFrame) -> dict:
    lstm = load_seed1("lstm_T1_L1_Seed1")
    mamba = load_seed1("mamba3_T1_L3_Seed1")
    metrics = ["NSE", "KGE", "Corr", "PBias", "FHV", "FLV", "AFHV", "AFLV", "AFMV"]
    out: dict = {"medians": {}, "tleak": {}}
    diffs = {}
    for m in metrics:
        if m not in lstm.columns or m not in mamba.columns:
            continue
        out["medians"][m] = {
            "lstm": float(lstm[m].median()),
            "mamba3": float(mamba[m].median()),
        }
        d = mamba[m] - lstm[m]  # Mamba-3 minus LSTM
        diffs[m] = d
        r5, n5 = rho(panel["dnse"], d.reindex(panel.index))
        add("seed1_signatures", f"d_{m}_vs_dnse5seed", r5, n5)
        out.setdefault("rho_vs_dnse5", {})[m] = r5

    # Bias ratio beta = 1 + PBias/100, as plotted in Figure A1 panel (d).
    beta_l = 1.0 + lstm["PBias"] / 100.0
    beta_m = 1.0 + mamba["PBias"] / 100.0
    out["medians"]["beta"] = {"lstm": float(beta_l.median()),
                              "mamba3": float(beta_m.median())}
    r, n = rho(panel["dnse"], (beta_m - beta_l).reindex(panel.index))
    add("seed1_signatures", "d_beta_vs_dnse5seed", r, n)
    out["rho_vs_dnse5"]["beta"] = r

    # Seed-1 gap itself, to check that Seed 1 tracks the five-seed gap.
    dnse1 = lstm["NSE"] - mamba["NSE"]
    r, n = rho(panel["dnse"], dnse1.reindex(panel.index))
    add("seed1_signatures", "dnse_seed1_vs_dnse5seed", r, n)
    out["dnse_seed1_vs_dnse5"] = r

    # Tercile profiles for runoff ratio and seasonality.
    terc: dict = {}
    for attr, lab in (("runoff_ratio", "runoff"), ("p_seasonality", "seasonality")):
        frame = panel[[attr, "dnse"]].copy()
        frame["bin"] = pd.qcut(frame[attr].rank(method="first"), 3,
                               labels=["low", "mid", "high"])
        sub: dict = {}
        for name, series in (("dnse", panel["dnse"]),
                             ("d_beta", (beta_m - beta_l)),
                             ("d_corr", diffs.get("Corr")),
                             ("d_fhv", diffs.get("FHV"))):
            if series is None:
                continue
            s = series.reindex(frame.index)
            sub[name] = [float(s[frame["bin"] == b].median())
                         for b in ("low", "mid", "high")]
        terc[lab] = sub
        add("seed1_signatures", f"tercile_medians_{lab}", float("nan"),
            int(len(frame)), json.dumps(sub))
    out["terciles"] = terc
    return out


# --------------------------------------------------------------------------
# Layer 3: peak events (Figure A4) aggregated per basin
# --------------------------------------------------------------------------
def peak_analysis(panel: pd.DataFrame) -> dict:
    raw = pd.read_csv(FIG_SRC / "figA4_peak_events_data.csv",
                      dtype={"gauge_id": str})
    ev = raw[raw["record_type"] == "event"].copy()
    ev["gauge_id"] = zfill8(ev["gauge_id"])
    per: dict[str, pd.DataFrame] = {}
    for model, grp in ev.groupby("model"):
        agg = grp.groupby("gauge_id").agg(
            n_events=("event_number", "size"),
            abs_timing=("peak_timing_error_days", lambda s: s.abs().mean()),
            abs_magerr=("peak_magnitude_error", lambda s: s.abs().mean()),
            med_magerr=("peak_magnitude_error", "median"),
            abs_volerr=("event_volume_error", lambda s: s.abs().mean()),
            med_volerr=("event_volume_error", "median"),
        )
        per[model] = agg
    lstm, mamba = per["LSTM"], per["Mamba"]
    common = lstm.index.intersection(mamba.index).intersection(panel.index)
    out: dict = {"n_basins": int(len(common)),
                 "medians": {}, "rho_vs_dnse5": {}, "terciles": {}}
    diffs = {}
    for col in ("abs_timing", "abs_magerr", "abs_volerr"):
        d = mamba.loc[common, col] - lstm.loc[common, col]
        diffs[col] = d
        r, n = rho(panel.loc[common, "dnse"], d)
        add("peak_events", f"d_{col}_vs_dnse5seed", r, n)
        out["rho_vs_dnse5"][col] = r
        out["medians"][col] = {
            "lstm": float(lstm.loc[common, col].median()),
            "mamba3": float(mamba.loc[common, col].median()),
        }
    for col in ("med_magerr", "med_volerr"):
        d = mamba.loc[common, col] - lstm.loc[common, col]
        r, n = rho(panel.loc[common, "dnse"], d)
        add("peak_events", f"d_{col}_vs_dnse5seed", r, n)
        out["rho_vs_dnse5"][col] = r

    for attr, lab in (("runoff_ratio", "runoff"), ("p_seasonality", "seasonality")):
        frame = panel.loc[common, [attr]].copy()
        frame["bin"] = pd.qcut(frame[attr].rank(method="first"), 3,
                               labels=["low", "mid", "high"])
        sub = {}
        for name, series in (("dnse", panel.loc[common, "dnse"]),
                             ("d_abs_magerr", diffs["abs_magerr"]),
                             ("d_abs_timing", diffs["abs_timing"]),
                             ("d_abs_volerr", diffs["abs_volerr"])):
            s = series.reindex(frame.index)
            sub[name] = [float(s[frame["bin"] == b].median())
                         for b in ("low", "mid", "high")]
        out["terciles"][lab] = sub
        add("peak_events", f"tercile_medians_{lab}", float("nan"),
            int(len(frame)), json.dumps(sub))
    return out


# --------------------------------------------------------------------------
# Layer 4: aggregated FDC and residual curves (Figures A2, A3)
# --------------------------------------------------------------------------
def curve_analysis() -> dict:
    fdc = pd.read_csv(FIG_SRC / "figA2_flow_duration_data.csv")
    fdc = fdc[fdc["panel"] == "relative_error"].copy()
    bands = {"top2pct": (0.0, 0.02), "upper_mid": (0.02, 0.50),
             "lower_mid": (0.50, 0.98), "bottom2pct": (0.98, 1.01)}
    fdc_out: dict = {}
    for model, grp in fdc.groupby("model"):
        if model == "Observed":
            continue
        fdc_out[model] = {}
        for name, (lo, hi) in bands.items():
            sub = grp[(grp["exceedance_probability"] >= lo) &
                      (grp["exceedance_probability"] < hi)]
            val = float(sub["median_relative_error"].median()) if len(sub) else float("nan")
            fdc_out[model][name] = val
            add("fdc_curve", f"{model}_{name}_median_rel_err", float("nan"),
                int(len(sub)), f"{val:.4f}")

    res = pd.read_csv(FIG_SRC / "figA3_residual_diagnostics_data.csv")
    res = res[res["panel"] == "residual_trend"].copy()
    res_out: dict = {}
    for model, grp in res.groupby("model"):
        grp = grp.sort_values("flow_center_m3s")
        pts: dict = {}
        for target in (1.0, 10.0, 100.0):
            i = int((grp["flow_center_m3s"] - target).abs().idxmin())
            pts[f"near_{target:g}"] = {
                "flow_center": float(grp.loc[i, "flow_center_m3s"]),
                "median_signed_residual": float(grp.loc[i, "median_signed_residual_m3s"]),
            }
        # Zero crossing by linear interpolation in log flow.
        x = np.log10(grp["flow_center_m3s"].to_numpy())
        y = grp["median_signed_residual_m3s"].to_numpy()
        cross = float("nan")
        for k in range(len(x) - 1):
            if y[k] == 0 or y[k] * y[k + 1] < 0:
                t = y[k] / (y[k] - y[k + 1])
                cross = float(10 ** (x[k] + t * (x[k + 1] - x[k])))
                break
        pts["zero_crossing_m3s"] = cross
        res_out[model] = pts
        add("residual_curve", f"{model}_zero_crossing", float("nan"),
            int(len(grp)), f"{cross:.3f}")
    return {"fdc_bands": fdc_out, "residual_points": res_out}


# --------------------------------------------------------------------------
# Layer 5: state replay panel (Seeds 1-3, 20 basins)
# --------------------------------------------------------------------------
def state_analysis(panel: pd.DataFrame) -> dict:
    frames_m, frames_l = [], []
    for seed in (1, 2, 3):
        dm = pd.read_csv(MECH_DIR / f"mamba3_T1_L3_Seed{seed}" / "mechanism_daily.csv",
                         dtype={"gauge_id": str})
        dm["gauge_id"] = zfill8(dm["gauge_id"])
        frames_m.append(dm)
        dl = pd.read_csv(MECH_DIR / f"lstm_T1_L1_Seed{seed}" / "mechanism_daily.csv",
                         dtype={"gauge_id": str})
        dl["gauge_id"] = zfill8(dl["gauge_id"])
        frames_l.append(dl)
    dm = pd.concat(frames_m, ignore_index=True)
    dl = pd.concat(frames_l, ignore_index=True)

    out: dict = {"by_category": {}, "delta_precip_rho": {}, "forget_precip_rho": {},
                 "per_basin_rho_vs_dnse5": {}}
    for cat in ("snow", "wet", "dry"):
        subm = dm[dm["category"] == cat]
        subl = dl[dl["category"] == cat]
        out["by_category"][cat] = {
            "mamba_delta_median": float(subm["delta_mean"].median()),
            "mamba_delta_p95": float(subm["delta_mean"].quantile(0.95)),
            "lstm_forget_median": float(subl["gate_f"].median()),
            "lstm_forget_p05": float(subl["gate_f"].quantile(0.05)),
            "n_days": int(len(subm))}

    # Same-day response of the step size and the forget gate to rainfall,
    # computed basin by basin and then summarised by category.
    for cat in ("snow", "wet", "dry"):
        rhos_m, rhos_l = [], []
        for gid, grp in dm[dm["category"] == cat].groupby("gauge_id"):
            r, n = rho(grp["precip"], grp["delta_mean"])
            if n > 100:
                rhos_m.append(r)
        for gid, grp in dl[dl["category"] == cat].groupby("gauge_id"):
            r, n = rho(grp["precip"], grp["gate_f"])
            if n > 100:
                rhos_l.append(r)
        out["delta_precip_rho"][cat] = float(np.median(rhos_m)) if rhos_m else float("nan")
        out["forget_precip_rho"][cat] = float(np.median(rhos_l)) if rhos_l else float("nan")
        add("state_replay", f"delta_precip_rho_median_{cat}",
            out["delta_precip_rho"][cat], len(rhos_m))
        add("state_replay", f"forget_precip_rho_median_{cat}",
            out["forget_precip_rho"][cat], len(rhos_l))

    mean_delta = dm.groupby("gauge_id")["delta_mean"].mean()
    mean_forget = dl.groupby("gauge_id")["gate_f"].mean()
    common = mean_delta.index.intersection(mean_forget.index).intersection(panel.index)
    for name, series in (("mean_delta_mamba", mean_delta),
                         ("mean_forget_lstm", mean_forget)):
        r, n = rho(panel.loc[common, "dnse"], series.reindex(common))
        add("state_replay", f"{name}_vs_dnse5seed", r, n)
        out["per_basin_rho_vs_dnse5"][name] = r
    out["per_basin_medians"] = {
        "mean_delta_mamba": float(mean_delta.reindex(common).median()),
        "mean_forget_lstm": float(mean_forget.reindex(common).median()),
        "n_basins": int(len(common))}

    # Water balance by category from the per-basin summaries (Seeds 1-3 means).
    mb_m, mb_l = [], []
    for seed in (1, 2, 3):
        mb_m.append(pd.read_csv(MECH_DIR / f"mamba3_T1_L3_Seed{seed}" / "mechanism_summary.csv",
                                dtype={"gauge_id": str}))
        mb_l.append(pd.read_csv(MECH_DIR / f"lstm_T1_L1_Seed{seed}" / "mechanism_summary.csv",
                                dtype={"gauge_id": str}))
    summ_m = pd.concat(mb_m).groupby("gauge_id").mean(numeric_only=True)
    summ_l = pd.concat(mb_l).groupby("gauge_id").mean(numeric_only=True)
    cats = pd.concat(mb_m)[["gauge_id", "category"]].drop_duplicates().set_index("gauge_id")
    out["mass_balance_val_by_category"] = {}
    for cat in ("snow", "wet", "dry"):
        idx = cats[cats["category"] == cat].index
        out["mass_balance_val_by_category"][cat] = {
            "mamba3": float(summ_m.loc[idx, "mass_balance_val"].median()),
            "lstm": float(summ_l.loc[idx, "mass_balance_val"].median())}
    return out


def main() -> None:
    panel = pd.read_csv(BC_DIR / "basin_controls_merged.csv",
                        dtype={"gauge_id": str})
    panel["gauge_id"] = zfill8(panel["gauge_id"])
    panel = panel.set_index("gauge_id")

    summary = {
        "signatures_seed1": signature_analysis(panel),
        "peak_events": peak_analysis(panel),
        "curves": curve_analysis(),
        "state_replay": state_analysis(panel),
    }
    BC_DIR.mkdir(parents=True, exist_ok=True)
    (BC_DIR / "hydrology_cross_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(ROWS).to_csv(BC_DIR / "hydrology_cross.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
