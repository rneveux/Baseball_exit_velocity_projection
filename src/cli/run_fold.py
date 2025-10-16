# src/cli/run_fold.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.modeling.runner import fit_one_fold
from src.modeling.predict import predict_yplus1_mlb
from src.modeling.diagnostics import summarize_convergence


def main():
    ap = argparse.ArgumentParser(
        description="Fit one time-split fold (≤Y train, Y+1 test) and optionally produce Y+1 MLB predictions/metrics."
    )
    ap.add_argument("--model", required=True, help="Model key (e.g., M0, M1, M2, M3, M4)")
    ap.add_argument("--year", type=int, required=True, help="Validation target Y+1 (train on ≤ Y)")
    ap.add_argument("--save_root", required=True, help="Output directory for artifacts")
    ap.add_argument("--stan_dir", default="src/stan", help="Directory containing .stan files")
    ap.add_argument("--train_csv", default="data/exit_velo_project_data.csv")
    ap.add_argument("--validate_csv", default=None,
                    help="If provided, use this CSV (batter_id, age) for Y+1 projection instead of CV test split (final mode).")

    # sampling knobs
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--iter_warmup", type=int, default=300)
    ap.add_argument("--iter_sampling", type=int, default=300)
    ap.add_argument("--adapt_delta", type=float, default=0.98)
    ap.add_argument("--max_treedepth", type=int, default=12)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--age_center", type=float, default=27.0)

    # cleaning knobs
    ap.add_argument("--no_remove_bunts", action="store_true")
    ap.add_argument("--ev_min", type=float, default=20.0)
    ap.add_argument("--ev_cap", type=float, default=125.0)

    # extras
    ap.add_argument("--make_preds", action="store_true",
                    help="If set, produce Y+1 MLB predictions (and metrics if validate_csv not given).")
    ap.add_argument("--tag", default=None, help="Optional tag to append in filenames")
    ap.add_argument("--save_full_summary", action="store_true")

    args = ap.parse_args()

    outdir = Path(args.save_root)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Load training data
    df = pd.read_csv(args.train_csv)

    # 2) Fit one fold (season_reference = args.year)
    fit, stan_data, aux, (train_df, test_df), saved = fit_one_fold(
        df_all=df,
        model_key=args.model,
        stan_dir=args.stan_dir,
        val_year=args.year,
        save_root=str(outdir),
        remove_bunts=not args.no_remove_bunts,
        ev_min=args.ev_min, ev_cap=args.ev_cap,
        age_center=args.age_center,
        chains=args.chains,
        iter_warmup=args.iter_warmup,
        iter_sampling=args.iter_sampling,
        adapt_delta=args.adapt_delta,
        max_treedepth=args.max_treedepth,
        seed=args.seed,
        tag=args.tag,
        save_full_summary=args.save_full_summary,
    )

    print(f"[OK] Fit complete. Artifacts under: {outdir}")

    diag = summarize_convergence(fit, outdir, verbose=True)

    if not args.make_preds and not args.validate_csv:
        return  # fit-only

    # 3) Build Y+1 roster for prediction
    if args.validate_csv:
        # Final mode: use provided validate file (must contain batter_id, age)
        df_val = pd.read_csv(args.validate_csv)
        if not {"batter_id", "age"}.issubset(df_val.columns):
            raise ValueError("--validate_csv must have columns: batter_id, age")
        df_yplus1 = df_val[["batter_id", "age"]].copy()
        df_yplus1["season"] = int(args.year)
        eval_mode = "final"
    else:
        # CV mode: derive batter_id/age from test split (Y+1)
        df_yplus1 = test_df.groupby("batter_id", as_index=False)["age"].mean()
        df_yplus1["season"] = int(args.year)
        eval_mode = "cv"

    # 4) Predict Y+1 MLB for those batters
    include_year = ("u_year" in getattr(fit, "metadata", {}).stan_vars)
    preds = predict_yplus1_mlb(
        fit=fit,
        aux=aux,
        test_df=df_yplus1,
        val_year=args.year,
        age_center=args.age_center,
    )
    preds_fname = f"preds_{args.model}_{args.year}"
    if args.tag:
        preds_fname += f"_{args.tag}"
    preds_path = outdir / f"{preds_fname}.csv"
    preds.to_csv(preds_path, index=False)
    print(f"[OK] Saved predictions → {preds_path}")

    # 5) If CV mode, attach ground truth and save metrics
    if eval_mode == "cv":
        te = test_df.copy()
        if "level_abbr" in te.columns:
            te["level_abbr"] = te["level_abbr"].str.lower()
            te_mlb = te[te["level_abbr"] == "mlb"].copy()
        else:
            te_mlb = te.iloc[0:0]

        gt = (te_mlb.groupby("batter_id", as_index=False)
                     .agg(true_ev_mlb=("exit_velo", "mean"),
                          n_mlb_bip=("exit_velo", "size")))
        eval_df = preds.merge(gt, on="batter_id", how="inner")

        if not eval_df.empty:
            err = np.abs(eval_df["true_ev_mlb"] - eval_df["pred_ev_mean"]).to_numpy(float)
            w = eval_df["n_mlb_bip"].to_numpy(float)
            mae = float(err.mean())
            wmae = float((w * err).sum() / max(w.sum(), 1.0))
        else:
            mae = float("nan"); wmae = float("nan")

        metrics = pd.DataFrame([{
            "model": args.model,
            "val_season": args.year,
            "train_max_season": args.year - 1,
            "n_eval": int(len(eval_df)),
            "mae": None if np.isnan(mae) else round(mae, 3),
            "wmae": None if np.isnan(wmae) else round(wmae, 3),
        }])

        mets_fname = f"metrics_{args.model}_{args.year}"
        if args.tag:
            mets_fname += f"_{args.tag}"
        mets_path = outdir / f"{mets_fname}.csv"
        metrics.to_csv(mets_path, index=False)
        print(f"[OK] Saved metrics → {mets_path}")
        if not np.isnan(mae):
            print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()