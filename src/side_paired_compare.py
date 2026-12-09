"""Paired basin-level validation comparison: side Mamba-3 H96 L7 vs LSTM seed 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent.parent
SIDE = EXP / "results" / "side" / "val_basin_metrics.csv"
LSTM = EXP / "results" / "side" / "val_basin_metrics_lstm_s1.csv"

a = pd.read_csv(SIDE).set_index("gauge_id")
b = pd.read_csv(LSTM).set_index("gauge_id")
j = a.join(b, lsuffix="_mamba", rsuffix="_lstm", how="inner")
print("paired basins:", len(j))

for metric in ("NSE", "KGE"):
    d = (j[f"{metric}_mamba"] - j[f"{metric}_lstm"]).dropna()
    wins = int((d > 0).sum())
    print(f"\n{metric} side - LSTM (paired)")
    print(f"  median {d.median():+.4f} | mean {d.mean():+.4f}")
    print(f"  p10 {np.percentile(d, 10):+.4f} | p25 {np.percentile(d, 25):+.4f} | "
          f"p75 {np.percentile(d, 75):+.4f} | p90 {np.percentile(d, 90):+.4f}")
    print(f"  side wins {wins}/{len(d)} = {100 * wins / len(d):.1f}%")

print("\nNSE bands (side vs LSTM counts)")
for lo, hi in [(-1e9, 0), (0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1e9)]:
    label = f"[{lo}, {hi})"
    nm = int(((j.NSE_mamba >= lo) & (j.NSE_mamba < hi)).sum())
    nl = int(((j.NSE_lstm >= lo) & (j.NSE_lstm < hi)).sum())
    print(f"  {label:>14}: side {nm:3d} | LSTM {nl:3d}")

print("\nLargest side deficits")
d = (j.NSE_mamba - j.NSE_lstm).sort_values()
print(j.loc[d.index[:5], ["NSE_mamba", "NSE_lstm"]].assign(delta=d.head(5)).to_string())
print("\nLargest side gains")
print(j.loc[d.index[-5:], ["NSE_mamba", "NSE_lstm"]].assign(delta=d.tail(5)).to_string())
