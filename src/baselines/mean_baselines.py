# mean_baselines.py
import argparse
import time
import numpy as np
import pandas as pd

from cleaning import clean_ev
from split_data import make_time_splits


# ----------------------------
# Baseline-0: MLB-wide mean
# ----------------------------
def run_baseline_mean(
    df_all: pd.DataFrame,
    *,
    start_val_year: int = 2020,
    end_val_year: int = 2023,
    remove_bunts: bool = True,
    ev_min: float = 20.0,
    ev_cap: float = 125.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each Y+1 in [start_val_year..end_val_year]:
      - Train: seasons <= Y
      - Test:  season == Y+1
      - Prediction: constant == MLB mean EV computed on TRAIN (<=Y, MLB only).
      - Evaluate MAE on Y+1 MLB rows only, and wMAE weighted by MLB BIP per batter.
      - Outputs batter-level predictions for all batters present in Y+1
        (whatever level they played), and attaches true_ev_mlb when available.
    Returns:
      metrics, predictions
    """
    t0 = time.perf_counter()

    # Clean
    df_clean, _ = clean_ev(df_all, remove_bunts=remove_bunts, ev_min=ev_min, ev_cap=ev_cap)
    # Splits
    splits = make_time_splits(df_clean, start_val_year=start_val_year, end_val_year=end_val_year)

    metrics_rows = []
    all_preds = []

    for val_year, (tr, te) in splits.items():
        fold_t0 = time.perf_counter()
        if tr.empty or te.empty:
            metrics_rows.append({
                "train_max_season": val_year - 1,
                "val_season": val_year,
                "mlb_mean_ev_train": np.nan,
                "n_train_total": len(tr),
                "n_train_mlb": 0,
                "n_val_total": len(te),
                "n_val_mlb": 0,
                "mae_on_val_mlb": np.nan,
                "wmae_on_val_mlb": np.nan,
                "runtime_sec": round(time.perf_counter() - fold_t0, 3),
            })
            continue

        # MLB-only train mean
        tr_mlb = tr[tr.get("level_abbr", pd.Series(index=tr.index)).eq("mlb")]
        mean_ev = float(tr_mlb["exit_velo"].mean()) if not tr_mlb.empty else float(tr["exit_velo"].mean())

        # Y+1 MLB-only truth (per-batter mean and count for wMAE)
        te_mlb = te[te.get("level_abbr", pd.Series(index=te.index)).eq("mlb")]
        gt = (
            te_mlb.groupby("batter_id", as_index=False)["exit_velo"]
                  .mean()
                  .rename(columns={"exit_velo": "true_ev_mlb"})
        )
        gt_cnt = (
            te_mlb.groupby("batter_id").size().reset_index(name="n_mlb_bip")
        )
        gt_stats = gt.merge(gt_cnt, on="batter_id", how="left")

        # Batter-level predictions for ALL batters present in Y+1
        bat_ids = pd.to_numeric(te["batter_id"], errors="coerce").dropna().astype("Int64").unique()
        preds_df = pd.DataFrame({
            "batter_id": bat_ids,
            "season": int(val_year),
            "pred_ev_mlb_mean_baseline": mean_ev,
        })
        preds_df = preds_df.merge(gt, on="batter_id", how="left")
        all_preds.append(preds_df)

        # Metrics on MLB-only rows
        if not te_mlb.empty:
            # Unweighted MAE at row level
            y_true = te_mlb["exit_velo"].to_numpy(np.float32)
            y_pred = np.full_like(y_true, fill_value=mean_ev, dtype=np.float32)
            mae = float(np.mean(np.abs(y_true - y_pred)))

            # Weighted MAE at batter level (weights = MLB BIP count in Y+1)
            if not gt_stats.empty:
                err = np.abs(gt_stats["true_ev_mlb"] - mean_ev).to_numpy(float)
                w = gt_stats["n_mlb_bip"].to_numpy(float)
                wmae = float((w * err).sum() / max(w.sum(), 1.0))
            else:
                wmae = np.nan
        else:
            mae = np.nan
            wmae = np.nan

        metrics_rows.append({
            "train_max_season": val_year - 1,
            "val_season": val_year,
            "mlb_mean_ev_train": round(mean_ev, 3),
            "n_train_total": len(tr),
            "n_train_mlb": int(len(tr_mlb)),
            "n_val_total": len(te),
            "n_val_mlb": int(len(te_mlb)),
            "mae_on_val_mlb": round(mae, 3) if np.isfinite(mae) else np.nan,
            "wmae_on_val_mlb": round(wmae, 3) if np.isfinite(wmae) else np.nan,
            "runtime_sec": round(time.perf_counter() - fold_t0, 3),
        })

    total_runtime = round(time.perf_counter() - t0, 3)
    metrics = pd.DataFrame(metrics_rows)
    if not metrics.empty:
        metrics["total_runtime_sec"] = total_runtime
    predictions = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    return metrics, predictions


# -------------------------------------------------------------
# Baseline-1: Last MLB mean, else minors mean + global delta
# -------------------------------------------------------------
def run_baseline_lastmlb_or_minor_plus_delta(
    df_all: pd.DataFrame,
    *,
    start_val_year: int = 2020,
    end_val_year: int = 2023,
    remove_bunts: bool = True,
    ev_min: float = 20.0,
    ev_cap: float = 125.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each Y+1 in [start_val_year..end_val_year]:
      Train = seasons <= Y
      Test  = season == Y+1

      Prediction for MLB batters in Y+1:
        - If batter has MLB history in train: last MLB season mean EV (<= Y).
        - Else: batter's minors mean (<= Y) + global (MLB - minors) delta
                computed from players with both MLB and minors in train.

      Metrics: MAE and wMAE (weights = Y+1 MLB BIP per batter).
      Also records per-fold runtime and total runtime.
    """
    t0 = time.perf_counter()

    df = df_all.copy()
    df_clean, _ = clean_ev(df, remove_bunts=remove_bunts, ev_min=ev_min, ev_cap=ev_cap)
    splits = make_time_splits(df_clean, start_val_year=start_val_year, end_val_year=end_val_year)

    metrics_rows = []
    all_preds = []

    for val_year, (tr, te) in splits.items():
        fold_t0 = time.perf_counter()
        if tr.empty or te.empty:
            metrics_rows.append({
                "train_max_season": val_year - 1,
                "val_season": val_year,
                "n_train": len(tr),
                "n_train_mlb": 0,
                "n_train_minors": 0,
                "n_players_both_levels": 0,
                "minor_to_mlb_delta": np.nan,
                "n_val_mlb": 0,
                "mae_on_val_mlb": np.nan,
                "wmae_on_val_mlb": np.nan,
                "runtime_sec": round(time.perf_counter() - fold_t0, 3),
            })
            continue

        tr_mlb = tr[tr["level_abbr"] == "mlb"] if "level_abbr" in tr.columns else tr.iloc[0:0]
        tr_min = tr[tr["level_abbr"] != "mlb"] if "level_abbr" in tr.columns else tr.iloc[0:0]

        # 1) Last MLB season mean per batter (<= Y)
        if not tr_mlb.empty:
            mlb_season_means = (
                tr_mlb.groupby(["batter_id", "season"], as_index=False)["exit_velo"]
                      .mean()
                      .rename(columns={"exit_velo": "mlb_ev"})
            )
            idx_last = mlb_season_means.groupby("batter_id")["season"].idxmax()
            last_mlb_per_batter = (
                mlb_season_means.loc[idx_last, ["batter_id", "mlb_ev"]]
                .set_index("batter_id")["mlb_ev"]
            )
            mlb_global_mean = float(tr_mlb["exit_velo"].mean())
        else:
            last_mlb_per_batter = pd.Series(dtype=float)
            mlb_global_mean = float(tr["exit_velo"].mean())

        # 2) Minors mean per batter (<= Y)
        minors_mean_per_batter = (
            tr_min.groupby("batter_id")["exit_velo"].mean()
            if not tr_min.empty else pd.Series(dtype=float)
        )

        # 3) Global Minor→MLB delta
        if (not tr_mlb.empty) and (not tr_min.empty):
            mlb_mean_per_batter = tr_mlb.groupby("batter_id")["exit_velo"].mean()
            both = pd.DataFrame({
                "mlb_mean": mlb_mean_per_batter,
                "minors_mean": minors_mean_per_batter
            }).dropna()
            if not both.empty:
                delta = float((both["mlb_mean"] - both["minors_mean"]).mean())
                n_both = int(len(both))
            else:
                delta, n_both = 0.0, 0
        else:
            delta, n_both = 0.0, 0

        # Test on MLB-only
        te_mlb = te[te["level_abbr"] == "mlb"] if "level_abbr" in te.columns else te.iloc[0:0]
        if te_mlb.empty:
            metrics_rows.append({
                "train_max_season": val_year - 1,
                "val_season": val_year,
                "n_train": len(tr),
                "n_train_mlb": int(len(tr_mlb)),
                "n_train_minors": int(len(tr_min)),
                "n_players_both_levels": n_both,
                "minor_to_mlb_delta": round(delta, 3),
                "n_val_mlb": 0,
                "mae_on_val_mlb": np.nan,
                "wmae_on_val_mlb": np.nan,
                "runtime_sec": round(time.perf_counter() - fold_t0, 3),
            })
            continue

        # Truth per batter in Y+1 (MLB only) + counts for weights
        gt = (
            te_mlb.groupby("batter_id", as_index=False)["exit_velo"]
                  .mean()
                  .rename(columns={"exit_velo": "true_ev_mlb"})
        )
        gt_cnt = (
            te_mlb.groupby("batter_id").size().reset_index(name="n_mlb_bip")
        )
        gt_stats = gt.merge(gt_cnt, on="batter_id", how="left")

        bat_ids = gt["batter_id"].astype("Int64")
        preds = pd.DataFrame({"batter_id": bat_ids}).set_index("batter_id")
        preds["pred_ev_baseline"] = np.nan

        # Rule 1: last MLB
        if not last_mlb_per_batter.empty:
            common = preds.index.intersection(last_mlb_per_batter.index)
            preds.loc[common, "pred_ev_baseline"] = last_mlb_per_batter.reindex(common).to_numpy()

        # Rule 2: minors + delta
        need_fill = preds["pred_ev_baseline"].isna()
        if need_fill.any() and not minors_mean_per_batter.empty:
            m = minors_mean_per_batter.reindex(preds.index)
            preds.loc[need_fill, "pred_ev_baseline"] = (m[need_fill] + delta).to_numpy()

        # Rule 3: global MLB mean fallback
        need_fill = preds["pred_ev_baseline"].isna()
        if need_fill.any():
            preds.loc[need_fill, "pred_ev_baseline"] = mlb_global_mean

        preds = preds.reset_index()
        preds["season"] = int(val_year)
        preds = preds.merge(gt, on="batter_id", how="inner")

        # MAE (unweighted over batters) and wMAE (weighted by MLB BIP in Y+1)
        y_true = preds["true_ev_mlb"].to_numpy(np.float32)
        y_pred = preds["pred_ev_baseline"].to_numpy(np.float32)
        mae = float(np.mean(np.abs(y_true - y_pred)))

        tmp = preds.merge(gt_cnt, on="batter_id", how="left")
        err = np.abs(tmp["true_ev_mlb"] - tmp["pred_ev_baseline"]).to_numpy(float)
        w = tmp["n_mlb_bip"].to_numpy(float)
        wmae = float((w * err).sum() / max(w.sum(), 1.0))

        all_preds.append(preds[["batter_id", "season", "pred_ev_baseline", "true_ev_mlb"]])

        metrics_rows.append({
            "train_max_season": val_year - 1,
            "val_season": val_year,
            "n_train": len(tr),
            "n_train_mlb": int(len(tr_mlb)),
            "n_train_minors": int(len(tr_min)),
            "n_players_both_levels": n_both,
            "minor_to_mlb_delta": round(delta, 3),
            "n_val_mlb": int(len(te_mlb)),
            "mae_on_val_mlb": round(mae, 3),
            "wmae_on_val_mlb": round(wmae, 3),
            "runtime_sec": round(time.perf_counter() - fold_t0, 3),
        })

    total_runtime = round(time.perf_counter() - t0, 3)
    metrics = pd.DataFrame(metrics_rows)
    if not metrics.empty:
        metrics["total_runtime_sec"] = total_runtime
    predictions = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    return metrics, predictions


# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="EV baselines (B0: MLB mean, B1: last MLB or minors+delta).")
    ap.add_argument("--train_csv", required=True, help="Path to exit_velo_project_data.csv")
    ap.add_argument("--baseline", choices=["b0", "b1"], default="b0",
                    help="Which baseline to run: b0 (MLB mean) or b1 (last MLB / minors+delta).")
    ap.add_argument("--start_val_year", type=int, default=2020)
    ap.add_argument("--end_val_year", type=int, default=2023)
    ap.add_argument("--out_metrics_csv", default=None)
    ap.add_argument("--out_preds_csv", default=None)
    ap.add_argument("--no_remove_bunts", action="store_true")
    ap.add_argument("--ev_min", type=float, default=20.0)
    ap.add_argument("--ev_cap", type=float, default=125.0)
    args = ap.parse_args()

    t_all = time.perf_counter()

    df = pd.read_csv(args.train_csv)

    if args.baseline == "b0":
        metrics, preds = run_baseline_mean(
            df,
            start_val_year=args.start_val_year,
            end_val_year=args.end_val_year,
            remove_bunts=not args.no_remove_bunts,
            ev_min=args.ev_min,
            ev_cap=args.ev_cap,
        )
        out_metrics = args.out_metrics_csv or "baseline_b0_metrics.csv"
        out_preds = args.out_preds_csv or "baseline_b0_predictions.csv"
    else:
        metrics, preds = run_baseline_lastmlb_or_minor_plus_delta(
            df,
            start_val_year=args.start_val_year,
            end_val_year=args.end_val_year,
            remove_bunts=not args.no_remove_bunts,
            ev_min=args.ev_min,
            ev_cap=args.ev_cap,
        )
        out_metrics = args.out_metrics_csv or "baseline_b1_metrics.csv"
        out_preds = args.out_preds_csv or "baseline_b1_predictions.csv"

    metrics.to_csv(out_metrics, index=False)
    preds.to_csv(out_preds, index=False)

    print(f"\n=== Baseline {args.baseline.upper()} CV metrics ===")
    if not metrics.empty:
        print(metrics.to_string(index=False))
        mae_col = "mae_on_val_mlb"
        wmae_col = "wmae_on_val_mlb"
        if mae_col in metrics.columns:
            mean_mae = metrics[mae_col].dropna().mean()
            if np.isfinite(mean_mae):
                print(f"\nMean MAE across folds (MLB-only): {mean_mae:.3f}")
        if wmae_col in metrics.columns:
            mean_wmae = metrics[wmae_col].dropna().mean()
            if np.isfinite(mean_wmae):
                print(f"Mean wMAE across folds (weighted by MLB BIP): {mean_wmae:.3f}")
        if "runtime_sec" in metrics.columns:
            avg_fold_rt = metrics["runtime_sec"].dropna().mean()
            print(f"Avg per-fold runtime: {avg_fold_rt:.3f}s")
        if "total_runtime_sec" in metrics.columns and not metrics["total_runtime_sec"].isna().all():
            print(f"Total baseline runtime (incl. prep): {metrics['total_runtime_sec'].iloc[0]:.3f}s")
    else:
        print("No folds produced (check seasons).")

    print(f"\nWrote metrics  → {out_metrics}")
    print(f"Wrote predictions → {out_preds}")

    print(f"\nEnd-to-end wall time: {time.perf_counter() - t_all:.3f}s")


if __name__ == "__main__":
    main()
