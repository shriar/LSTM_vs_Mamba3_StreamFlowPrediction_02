"""Compare the side Mamba-3 H96/L7 run with the best LSTM ladder cells.

Validation only: the side run has never opened the test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent.parent
OUT = EXP / "output"

SIDE = OUT / "Mamba3_7L" / "Tier1_Ep60_Variant-standard_V3_head32_H96_L7_dConv4_Seed1" / "All"
LSTM_DIR = OUT / "LSTM_1L"


def best_row(csv: Path) -> dict | None:
    if not csv.is_file():
        return None
    df = pd.read_csv(csv)
    if df.empty:
        return None
    i = df["val_median_nse"].idxmax()
    row = df.loc[i]
    return {
        "epochs_run": int(df["epoch"].max()),
        "best_epoch": int(row["epoch"]),
        "val_nse": float(row["val_median_nse"]),
        "val_kge": float(row["val_median_kge"]),
        "train_nse": float(row["train_median_nse"]),
    }


def params(run: Path) -> int | None:
    m = run / "master.json"
    if not m.is_file():
        return None
    d = json.loads(m.read_text(encoding="utf-8"))
    model = d.get("model") or {}
    for key in ("parameters", "n_parameters", "param_count"):
        if key in model:
            return int(model[key])
    return None


def main() -> None:
    side = best_row(SIDE / "val_metrics.csv")
    print("SIDE  Mamba-3 H96 L7")
    print(side, "params", params(SIDE))

    rows = []
    for seed in range(1, 6):
        run = LSTM_DIR / f"Tier1_200K_Ep60_Bs128_Rho365_H162_L1_Seed{seed}" / "All"
        b = best_row(run / "val_metrics.csv")
        if b:
            rows.append({"seed": seed, **b, "params": params(run)})

    lstm = pd.DataFrame(rows)
    print("\nLSTM 1L H162 (headline cell)")
    print(lstm.to_string(index=False))
    if not lstm.empty:
        print(
            "\nLSTM best-per-seed: "
            f"median {lstm.val_nse.median():.4f} | "
            f"mean {lstm.val_nse.mean():.4f} | "
            f"min {lstm.val_nse.min():.4f} | max {lstm.val_nse.max():.4f}"
        )
        print(f"LSTM seeds beating the side run: {int((lstm.val_nse > side['val_nse']).sum())}/5")

    if side and not lstm.empty:
        print(
            f"\nDelta (side - LSTM median of best-per-seed): "
            f"{side['val_nse'] - lstm.val_nse.median():+.4f} NSE"
        )


if __name__ == "__main__":
    main()
