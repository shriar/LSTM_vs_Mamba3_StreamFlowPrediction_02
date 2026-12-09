"""Three-way validation comparison: H50/L10, H96/L7, LSTM seed 1."""

from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent.parent
S = EXP / "results" / "side"
runs = {
    "Mamba-3 H50 L10": S / "val_basin_metrics_h50_l10.csv",
    "Mamba-3 H96 L7": S / "val_basin_metrics.csv",
    "LSTM 1L H162": S / "val_basin_metrics_lstm_s1.csv",
}
frames = {k: pd.read_csv(v).set_index("gauge_id") for k, v in runs.items()}

print("Summary")
for k, f in frames.items():
    print(
        f"  {k:18s} NSE med {f.NSE.median():.4f} mean {f.NSE.mean():.4f} "
        f"p10 {np.percentile(f.NSE,10):.4f} | KGE med {f.KGE.median():.4f} "
        f"| NSE<0 {int((f.NSE<0).sum())}"
    )


def paired(a: str, b: str) -> None:
    j = frames[a].join(frames[b], lsuffix="_a", rsuffix="_b", how="inner")
    for metric in ("NSE", "KGE"):
        d = (j[f"{metric}_a"] - j[f"{metric}_b"]).dropna()
        wins = int((d > 0).sum())
        print(
            f"  {a} - {b} {metric}: median {d.median():+.4f} | mean {d.mean():+.4f} "
            f"| wins {wins}/{len(d)} ({100*wins/len(d):.1f}%)"
        )


print("\nPaired")
paired("Mamba-3 H50 L10", "LSTM 1L H162")
paired("Mamba-3 H96 L7", "LSTM 1L H162")
paired("Mamba-3 H50 L10", "Mamba-3 H96 L7")
