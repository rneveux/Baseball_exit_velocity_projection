# --- calibration_2023.py (or a notebook cell) --------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cleaning import clean_ev
from time_split import make_time_splits

def plot_calibration_2023(
    preds_csv: str,
    train_csv: str = "data/exit_velo_project_data.csv",
    year: int = 2023,
    *,
    remove_bunts: bool = True,
    ev_min: float = 20.0,
    ev_cap: float = 125.0,
    pred_col: str | None = None,
    save_path: str | None = "outputs/calibration_2023.png",
):
    """
    Build per-batter calibration for Y+1=year:
      - true_ev_mlb = mean MLB EV in Y+1 from raw data
      - pred_ev_*   = predictions loaded from preds_csv
    Bins by predicted values (quantile bins), plots binned means, 45° line,
    and LS fit line with slope/intercept annotated.

    preds_csv must include columns: batter_id, season==year, and either:
       'pred_ev_mean' (model) or 'pred_ev_baseline'/'pred_ev_mlb_mean_baseline' (baselines).
    """
    # 1) load predictions
    preds = pd.read_csv(preds_csv)
    preds = preds[preds["season"].astype(int) == int(year)].copy()

    # pick prediction column automatically if not provided
    cand_cols = ["pred_ev_mean", "pred_ev_baseline", "pred_ev_mlb_mean_baseline"]
    if pred_col is None:
        got = [c for c in cand_cols if c in preds.columns]
        if not got:
            raise ValueError(f"Prediction column not found. Expected one of {cand_cols} in {preds_csv}.")
        pred_col = got[0]

    preds = preds[["batter_id", pred_col]].rename(columns={pred_col: "pred"})

    # 2) rebuild ground truth MLB mean EV in Y+1 from training data
    raw = pd.read_csv(train_csv)
    df_clean, _ = clean_ev(raw, remove_bunts=remove_bunts, ev_min=ev_min, ev_cap=ev_cap)
    splits = make_time_splits(df_clean, start_val_year=year, end_val_year=year)
    _, te = splits[year]

    te = te.copy()
    if "level_abbr" in te.columns:
        te["level_abbr"] = te["level_abbr"].str.lower()
        te_mlb = te[te["level_abbr"] == "mlb"].copy()
    else:
        te_mlb = te.iloc[0:0]

    gt = (te_mlb.groupby("batter_id", as_index=False)["exit_velo"]
                  .mean().rename(columns={"exit_velo": "true"}))

    # 3) join pairs (per-batter)
    df = preds.merge(gt, on="batter_id", how="inner").dropna(subset=["pred","true"])
    if df.empty:
        raise ValueError("No overlap between predictions and Y+1 MLB ground truth. Check files/fold.")

    # 4) bin by predicted value (quantile bins with fallback)
    try:
        df["bin"] = pd.qcut(df["pred"], q=min(12, max(3, df["pred"].nunique())), duplicates="drop")
    except Exception:
        # fallback: equal-width bins
        df["bin"] = pd.cut(df["pred"], bins=12)

    binned = (df.groupby("bin", observed=True)
                .agg(pred_bin=("pred","mean"),
                     true_bin=("true","mean"),
                     n=("pred","size"))
                .dropna()
                .sort_values("pred_bin"))

    # 5) slope/intercept on raw pairs
    x = df["pred"].to_numpy(float)
    y = df["true"].to_numpy(float)
    slope, intercept = np.polyfit(x, y, deg=1)

    # 6) plot
    plt.figure(figsize=(6.2, 5.4))
    plt.scatter(binned["pred_bin"], binned["true_bin"], s=35, alpha=0.9)
    lo = float(min(x.min(), y.min())) - 0.5
    hi = float(max(x.max(), y.max())) + 0.5
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)  # 45°
    # fitted line (show through the same window)
    xs = np.linspace(lo, hi, 50)
    plt.plot(xs, slope*xs + intercept, linewidth=1)

    plt.xlabel("Predicted per-batter MLB EV (mph)")
    plt.ylabel("True per-batter MLB EV (mph)")
    plt.title(f"Calibration – {year} fold (binned means)\n"
              f"LS fit on pairs: y = {slope:.3f} x + {intercept:.3f}   (n={len(df)})")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"[OK] Saved calibration plot → {save_path}")
    plt.show()