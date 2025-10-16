# src/modeling/diagnostics.py
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def _base_name(x: str) -> str:
    """Strip index from a Stan variable name, e.g. 'beta_level[3]' -> 'beta_level'."""
    i = x.find('[')
    return x if i < 0 else x[:i]

def summarize_convergence(
    fit,
    outdir,
    *,
    important_params=None,
    rhat_thresh: float = 1.01,
    ess_thresh: int = 400,
    verbose: bool = True,
) -> dict:
    """
    Summarize convergence for key parameter groups and save artifacts.

    Saves:
      - {outdir}/convergence_summary.csv : wide summary per group (Rhat max, ESS mins, etc.)
      - {outdir}/diagnose.txt            : Stan's diagnose() output (if available)

    Returns a dict with quick stats & flags.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if important_params is None:
        important_params = [
            "lp__", "alpha", "beta_t", "beta_age1", "beta_age2",
            "sigma", "tau_batter", "tau_year", "tau_pitcher",
            "beta_level", "delta_level", "tau_lev",
        ]

    # 1) R-hat / ESS per group
    summ = fit.summary()  # pandas.DataFrame indexed by variable names
    rows = []
    for base in important_params:
        idx = [name for name in summ.index if _base_name(name) == base]
        if not idx:
            continue
        sub = summ.loc[idx]
        rows.append({
            "param_group": base,
            "n_params": int(len(sub)),
            "R_hat_max": float(sub["R_hat"].max()),
            "ESS_bulk_min": float(sub["ESS_bulk"].min()),
            "ESS_tail_min": float(sub["ESS_tail"].min()),
            "Mean_mean": float(sub["Mean"].mean()),
            "StdDev_mean": float(sub["StdDev"].mean()),
        })
    conv = pd.DataFrame(rows).sort_values("param_group").reset_index(drop=True)

    # 2) Sampler diagnostics from per-draw columns
    try:
        draws = fit.draws_pd()
    except Exception:
        draws = None

    n_div = int(draws["divergent__"].sum()) if (draws is not None and "divergent__" in draws) else 0

    try:
        max_td_conf = fit.runset.infer_max_treedepth()
    except Exception:
        max_td_conf = None

    td_hits = 0
    if (draws is not None) and (max_td_conf is not None) and ("treedepth__" in draws):
        td_hits = int((draws["treedepth__"] == max_td_conf).sum())

    acc_med = float(draws["accept_stat__"].median()) if (draws is not None and "accept_stat__" in draws) else float("nan")

    # 3) Quick flags
    bad_rhat = conv[conv["R_hat_max"] > rhat_thresh]
    low_ess  = conv[(conv["ESS_bulk_min"] < ess_thresh) | (conv["ESS_tail_min"] < ess_thresh)]

    # 4) Print
    if verbose:
        print("\n=== Convergence summary (key groups) ===")
        if not conv.empty:
            print(conv.to_string(index=False))
        else:
            print("(no matching parameters found in summary)")

        print("\n=== Sampler diagnostics ===")
        print(f"Divergences: {n_div}")
        if max_td_conf is not None and draws is not None and "treedepth__" in draws:
            pct_td = 100.0 * td_hits / max(1, len(draws))
            print(f"Max treedepth hits: {td_hits} ({pct_td:.1f}% of draws) [max_treedepth={max_td_conf}]")
        if not np.isnan(acc_med):
            print(f"accept_stat__ median: {acc_med:.3f} (target ~0.8–0.9+)")

        if (not bad_rhat.empty) or (not low_ess.empty) or (n_div > 0) or (td_hits > 0):
            print("\n[WARN] Potential issues detected:")
            if not bad_rhat.empty:
                print(" - R_hat >", rhat_thresh, ":", ", ".join(bad_rhat['param_group'].tolist()))
            if not low_ess.empty:
                print(" - ESS <", ess_thresh, ":", ", ".join(low_ess['param_group'].tolist()))
            if n_div > 0:
                print(f" - Divergences: {n_div} (consider higher adapt_delta or reparametrization)")
            if td_hits > 0 and max_td_conf is not None:
                print(f" - Treedepth saturations: {td_hits} (consider increasing max_treedepth or more warmup)")

    # 5) Save artifacts
    conv_path = outdir / "convergence_summary.csv"
    if not conv.empty:
        conv.to_csv(conv_path, index=False)

    diag_path = None
    try:
        diag_txt = fit.diagnose()
        diag_path = outdir / "diagnose.txt"
        with open(diag_path, "w", encoding="utf-8") as f:
            f.write(diag_txt)
    except Exception as e:
        if verbose:
            print(f"(diagnose() not available: {e})", file=sys.stderr)

    return {
        "summary_df": conv,
        "divergences": n_div,
        "treedepth_hits": td_hits,
        "max_treedepth": max_td_conf,
        "accept_stat_median": acc_med,
        "conv_csv": str(conv_path),
        "diagnose_txt": (str(diag_path) if diag_path else None),
        "rhat_thresh": rhat_thresh,
        "ess_thresh": ess_thresh,
    }