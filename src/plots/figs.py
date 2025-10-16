# src/cli/figs.py
import argparse
from pathlib import Path
import warnings
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project imports
from src.cleaning import clean_ev
from src.split_data import make_time_splits


def _preds_path(save_root: Path, model: str, year: int, tag: str | None) -> Path:
    base = f"preds_{model}_{year}"
    if tag:
        base += f"_{tag}"
    return save_root / f"{model}_{year}/{base}.csv"


def _load_preds(save_root: Path, model: str, year: int, tag: str | None) -> pd.DataFrame:
    p = _preds_path(save_root, model, year, tag)
    if not p.exists():
        raise FileNotFoundError(f"Missing preds csv: {p}")
    df = pd.read_csv(p)
    req = {"batter_id", "season", "pred_ev_mean", "pred_ev_p05", "pred_ev_p95"}
    if not req.issubset(df.columns):
        raise ValueError(f"Preds CSV must contain {req}. Found: {set(df.columns)}")
    return df


def _load_and_split(train_csv: Path, val_year: int, remove_bunts: bool, ev_min: float, ev_cap: float):
    raw = pd.read_csv(train_csv)
    if "level_abbr" in raw.columns:
        raw["level_abbr"] = raw["level_abbr"].astype(str).str.lower().str.strip()
    df_clean, _rpt = clean_ev(raw, remove_bunts=remove_bunts, ev_min=ev_min, ev_cap=ev_cap)
    splits = make_time_splits(df_clean, start_val_year=val_year, end_val_year=val_year)
    train_df, test_df = splits[val_year]
    return train_df, test_df


def _eval_df_from_test(preds: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    te = test_df.copy()
    if "level_abbr" in te.columns:
        te["level_abbr"] = te["level_abbr"].astype(str).str.lower().str.strip()
        te_mlb = te[te["level_abbr"] == "mlb"].copy()
    else:
        te_mlb = te.iloc[0:0].copy()

    gt = (te_mlb.groupby("batter_id", as_index=False)
                 .agg(true_ev_mlb=("exit_velo", "mean"),
                      n_mlb_bip=("exit_velo", "size")))
    eval_df = preds.merge(gt, on="batter_id", how="inner")
    return eval_df


def _compute_baseline_from_train(train_df: pd.DataFrame) -> float:
    df = train_df.copy()
    if "level_abbr" in df.columns:
        df["level_abbr"] = df["level_abbr"].astype(str).str.lower().str.strip()
        df = df[df["level_abbr"] == "mlb"]
    if df.empty:
        return float(df["exit_velo"].mean()) if "exit_velo" in df.columns else np.nan
    return float(df["exit_velo"].mean())


def plot_calibration_and_lift(eval_df: pd.DataFrame,
                              baseline_const: float,
                              outpath: Path,
                              title_suffix: str = "",
                              dpi: int = 200):
    if eval_df.empty:
        warnings.warn("No evaluation rows for calibration plot. Skipping.")
        return

    y_true = eval_df["true_ev_mlb"].to_numpy(float)
    y_pred = eval_df["pred_ev_mean"].to_numpy(float)
    w = eval_df["n_mlb_bip"].to_numpy(float)

    # Metrics for bars
    abs_err_model = np.abs(y_true - y_pred)
    mae_model = abs_err_model.mean()
    wmae_model = (w * abs_err_model).sum() / max(w.sum(), 1.0)

    abs_err_base = np.abs(y_true - baseline_const)
    mae_base = abs_err_base.mean()
    wmae_base = (w * abs_err_base).sum() / max(w.sum(), 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=dpi)

    # Left: calibration
    ax = axes[0]
    x = y_true
    y = y_pred
    ylo = eval_df["pred_ev_p05"].to_numpy(float)
    yhi = eval_df["pred_ev_p95"].to_numpy(float)
    sizes = 10 + 2 * np.sqrt(np.clip(w, 1, None))

    ax.vlines(x, ylo, yhi, alpha=0.20, linewidth=0.5)
    ax.scatter(x, y, s=sizes, alpha=0.6, edgecolor="none")
    lo = float(min(x.min(), y.min()) - 1.0)
    hi = float(max(x.max(), y.max()) + 1.0)
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)

    ax.set_xlabel("Observed 2024 MLB mean EV (mph)")
    ax.set_ylabel("Predicted 2024 MLB mean EV (mph)")
    ax.set_title(f"Calibration{title_suffix}")

    # Right: lift bars
    ax2 = axes[1]
    labels = ["Baseline\n(MLB train mean)", "Model"]
    mae_vals = [mae_base, mae_model]
    wmae_vals = [wmae_base, wmae_model]
    xbar = np.arange(len(labels))
    width = 0.35
    ax2.bar(xbar - width/2, mae_vals, width, label="MAE")
    ax2.bar(xbar + width/2, wmae_vals, width, label="wMAE")
    for xi, v in zip(xbar - width/2, mae_vals):
        ax2.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    for xi, v in zip(xbar + width/2, wmae_vals):
        ax2.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(xbar); ax2.set_xticklabels(labels)
    ax2.set_ylabel("Error (mph)")
    ax2.legend()
    ax2.set_title(f"Lift vs Baseline{title_suffix}")

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_shrinkage_and_error(preds: pd.DataFrame,
                             train_df: pd.DataFrame,
                             eval_df: pd.DataFrame,
                             outpath: Path,
                             title_suffix: str = "",
                             dpi: int = 200):
    prior_counts = (train_df.groupby("batter_id", as_index=False)
                           .agg(prior_bips=("exit_velo", "size")))

    ci = preds[["batter_id", "pred_ev_p05", "pred_ev_p95"]].copy()
    ci["ci90_width"] = ci["pred_ev_p95"] - ci["pred_ev_p05"]

    df_left = ci.merge(prior_counts, on="batter_id", how="left").fillna({"prior_bips": 0})
    df_left["prior_bips"] = df_left["prior_bips"].astype(int)

    df_right = (eval_df[["batter_id", "true_ev_mlb", "n_mlb_bip"]]
                .merge(preds[["batter_id", "pred_ev_mean"]], on="batter_id", how="left")
                .merge(prior_counts, on="batter_id", how="left")
                .fillna({"prior_bips": 0}))
    df_right["abs_err"] = (df_right["true_ev_mlb"] - df_right["pred_ev_mean"]).abs()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=dpi)

    ax = axes[0]
    ax.scatter(df_left["prior_bips"], df_left["ci90_width"], s=10, alpha=0.6, edgecolor="none")
    ax.set_xlabel("Prior BIPs in TRAIN (≤ Y)")
    ax.set_ylabel("CI90 width of predicted MLB mean EV (mph)")
    ax.set_title(f"Uncertainty Funnel{title_suffix}")

    ax2 = axes[1]
    sizes = 10 + 2 * np.sqrt(np.clip(df_right["n_mlb_bip"].to_numpy(float), 1, None))
    ax2.scatter(df_right["prior_bips"], df_right["abs_err"], s=sizes, alpha=0.6, edgecolor="none")
    ax2.axhline(0.0, linewidth=1, linestyle=":")
    ax2.set_xlabel("Prior BIPs in TRAIN (≤ Y)")
    ax2.set_ylabel("Absolute error (mph)")
    ax2.set_title(f"Error vs Prior Information{title_suffix}")

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _weighted_mean_std(x: np.ndarray, w: np.ndarray | None):
    if w is None:
        mu = float(np.mean(x))
        sigma = float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
        return mu, sigma
    w = np.asarray(w, dtype=float)
    w_sum = w.sum()
    if w_sum <= 0:
        return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    mu = float((w * x).sum() / w_sum)
    var = float((w * (x - mu) ** 2).sum() / w_sum)
    sigma = math.sqrt(max(var, 0.0))
    return mu, sigma


def _mlb_in_train_map(train_df: pd.DataFrame) -> dict[int, bool]:
    """batter_id -> True if seen at MLB in TRAIN (≤Y), else False (minors-only or unseen)."""
    df = train_df.copy()
    if "level_abbr" in df.columns:
        df["level_abbr"] = df["level_abbr"].astype(str).str.lower().str.strip()
        mlb_ids = set(df.loc[df["level_abbr"] == "mlb", "batter_id"].unique())
    else:
        mlb_ids = set()
    seen_ids = set(df["batter_id"].unique())
    mp = {int(b): (int(b) in mlb_ids) for b in seen_ids}
    # anyone not in seen_ids implicitly maps to False (unseen -> Not-MLB-in-train)
    return mp


def plot_residual_curves(eval_df: pd.DataFrame,
                         train_df: pd.DataFrame,
                         outpath: Path,
                         resid_mode: str = "obs-minus-pred",
                         weight_by_mlb_bip: bool = False,
                         title_suffix: str = "",
                         dpi: int = 200):
    """
    Curve-only residual plot (peaks scaled to 1.0):
      - All evaluated batters
      - MLB-in-train (had MLB BIPs in TRAIN ≤ Y)
      - Not-MLB-in-train (minors-only in TRAIN + unseen in TRAIN)

    All curves are scaled so each has the same maximum height (peak = 1).
    """
    if eval_df.empty:
        warnings.warn("No evaluation rows for residual curves. Skipping.")
        return

    # Residuals
    y_true = eval_df["true_ev_mlb"].to_numpy(float)
    y_pred = eval_df["pred_ev_mean"].to_numpy(float)
    resid = (y_true - y_pred) if resid_mode == "obs-minus-pred" else (y_pred - y_true)
    xlab = "Residual (Observed − Predicted) (mph)" if resid_mode == "obs-minus-pred" else "Residual (Predicted − Observed) (mph)"
    weights = eval_df["n_mlb_bip"].to_numpy(float) if weight_by_mlb_bip else None

    # Group masks
    mp = _mlb_in_train_map(train_df)
    mlb_mask = np.array([mp.get(int(bid), False) for bid in eval_df["batter_id"]], dtype=bool)
    not_mlb_mask = ~mlb_mask  # minors-only + unseen

    groups = [
        ("All", np.ones_like(resid, dtype=bool), "-"),
        ("MLB in train", mlb_mask, "--"),
        ("Not-MLB in train", not_mlb_mask, ":"),
    ]

    # Compute weighted mean/std per group
    stats = []
    for name, mask, ls in groups:
        r = resid[mask]
        w = weights[mask] if weights is not None else None
        if r.size == 0:
            stats.append((name, np.nan, np.nan, 0, ls))
            continue
        mu, sigma = _weighted_mean_std(r, w)
        stats.append((name, mu, sigma, r.size, ls))

    # x-grid spanning all groups (mu ± 4σ) and empirical min/max
    xs = []
    rs_min, rs_max = float(np.min(resid)), float(np.max(resid))
    for _, mu, sigma, n, _ in stats:
        if not (math.isnan(mu) or math.isnan(sigma) or sigma == 0.0 or n == 0):
            xs.append(mu - 4.0 * sigma); xs.append(mu + 4.0 * sigma)
    xmin = min([rs_min] + xs) if xs else rs_min
    xmax = max([rs_max] + xs) if xs else rs_max
    x_grid = np.linspace(xmin, xmax, 600)

    # Build and scale PDFs so each peaks at 1.0
    curves = []
    for name, mu, sigma, n, ls in stats:
        if math.isnan(mu) or math.isnan(sigma) or sigma == 0.0 or n == 0:
            continue
        pdf = (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x_grid - mu) / sigma) ** 2)
        peak = float(np.max(pdf))
        if peak > 0:
            pdf = pdf / peak  # scale to peak = 1.0
        curves.append((name, mu, sigma, n, ls, pdf))

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=dpi)
    for name, mu, sigma, n, ls, pdf in curves:
        ax.plot(x_grid, pdf, linestyle=ls, linewidth=1.8,
                label=f"{name} (μ={mu:.2f}, σ={sigma:.2f}, n={n})")

    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel(xlab)
    ax.set_ylabel("Relative density (peak = 1)")
    ax.set_title(f"Residual Curves (normal fits, equal peak){title_suffix}")
    ax.legend(loc="upper right", framealpha=0.85, fontsize=9)

    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Make key evaluation figures for EV projection.")
    ap.add_argument("--model", required=True, help="Model key, e.g. M0, M1, M2...")
    ap.add_argument("--year", type=int, required=True, help="Validation target Y+1 (we plot against season==Y+1 MLB truth)")
    ap.add_argument("--save_root", required=True, help="Directory where preds_*.csv and metrics_*.csv were saved by run_fold.py")
    ap.add_argument("--train_csv", default="data/exit_velo_project_data.csv", help="Raw training CSV to rebuild CV split")
    ap.add_argument("--tag", default=None, help="Optional tag used when saving preds/metrics")
    # Cleaning knobs (must match those used in the fit for consistent splits)
    ap.add_argument("--no_remove_bunts", action="store_true")
    ap.add_argument("--ev_min", type=float, default=20.0)
    ap.add_argument("--ev_cap", type=float, default=125.0)
    # Output
    ap.add_argument("--figs_dir", default=None, help="Where to save figures (default: <save_root>/figs)")
    # Residual-curve options
    ap.add_argument("--resid_mode", choices=["obs-minus-pred", "pred-minus-obs"], default="obs-minus-pred",
                    help="Sign for residuals (default observed − predicted).")
    ap.add_argument("--resid_weight_by_bip", action="store_true",
                    help="Weight residual fits by MLB BIPs per batter.")
    args = ap.parse_args()

    save_root = Path(args.save_root)
    figs_dir = Path(args.figs_dir) if args.figs_dir else (save_root / "figs")

    preds = _load_preds(save_root, args.model, args.year, args.tag)
    train_df, test_df = _load_and_split(
        Path(args.train_csv),
        val_year=args.year,
        remove_bunts=not args.no_remove_bunts,
        ev_min=args.ev_min,
        ev_cap=args.ev_cap,
    )

    eval_df = _eval_df_from_test(preds, test_df)
    baseline_const = _compute_baseline_from_train(train_df)
    suffix = f" — {args.model} Y+1={args.year}"

    # 1) Calibration + Lift vs Baseline
    plot_calibration_and_lift(
        eval_df=eval_df,
        baseline_const=baseline_const,
        outpath=figs_dir / f"fig_calibration_lift_{args.model}_{args.year}.png",
        title_suffix=suffix,
    )

    # 2) Shrinkage/Uncertainty Funnel + Error vs Prior Info
    plot_shrinkage_and_error(
        preds=preds,
        train_df=train_df,
        eval_df=eval_df,
        outpath=figs_dir / f"fig_uncertainty_funnel_{args.model}_{args.year}.png",
        title_suffix=suffix,
    )

    # 3) Residual curves (normal fits): All vs MLB-in-train vs Not-MLB-in-train
    plot_residual_curves(
        eval_df=eval_df,
        train_df=train_df,
        outpath=figs_dir / f"fig_residual_curves_{args.model}_{args.year}.png",
        resid_mode=args.resid_mode,
        weight_by_mlb_bip=args.resid_weight_by_bip,
        title_suffix=suffix,
    )

    print(f"[OK] Saved figures under: {figs_dir}")


if __name__ == "__main__":
    main()