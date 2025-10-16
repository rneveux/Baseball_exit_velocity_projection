# src/modeling/predict.py
from __future__ import annotations
import numpy as np
import pandas as pd


def predict_yplus1_mlb(
    fit,
    aux: dict,
    test_df: pd.DataFrame,
    val_year: int,
    *,
    age_center: float = 27.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """
    Posterior predictive for the latent MLB mean EV in Y+1 for ALL batters present in test_df (season == val_year).

    Works across different model variants:
      - With batter REs (partial pooling): uses per-batter draws when seen; integrates b_new ~ N(0, tau_batter) when unseen.
      - Without batter REs (no pooling): omits batter effects entirely (b_draws = 0), still marks seen_in_train based on aux.
      - Without certain fixed effects (age, age^2, trend): treats missing coefficients as zero.

    Returns a DataFrame with columns:
      batter_id, season, pred_ev_mean, pred_ev_p05, pred_ev_p95, seen_in_train (bool)

    Notes:
      - Predicts at MLB baseline (no level offset) and season_t = 0 (Y+1 is the reference).
      - If the model includes a year RE, we set u_year(Y+1) = 0 (prior mean) for point predictions; intervals are from draws.
      - This returns uncertainty for the *latent mean*. To reflect realized season-average uncertainty,
        you could add sigma/sqrt(n_expected) per draw (not included here).
    """
    if rng is None:
        rng = np.random.default_rng(123)

    # ----- helper to retrieve draws or safe defaults -----
    def _get(name, default=None):
        try:
            return fit.stan_variable(name)
        except Exception:
            return default

    alpha   = _get("alpha")
    if alpha is None:
        raise ValueError("Required parameter 'alpha' not found in fit.")

    # Shapes
    ndraws = alpha.shape[0]

    # Fixed effects (default to zeros if not modeled)
    zero_draws = np.zeros_like(alpha)
    beta_t  = _get("beta_t",    zero_draws)  # trend (may be absent)
    beta_a1 = _get("beta_age1", zero_draws)  # age   (may be absent)
    beta_a2 = _get("beta_age2", zero_draws)  # age^2 (may be absent)

    # Random effects (may be absent in ablations)
    tau_bat  = _get("tau_batter", None)      # scale for unseen batters (if present)
    b_batter = _get("b_batter",  None)       # draws x B (if present)

    # Batter index map from training (Stan 1..B order); present in aux even if REs are ablated
    bat_levels = aux.get("bat_levels", [])
    idx_map = {int(bid): (i + 1) for i, bid in enumerate(bat_levels)}  # batter_id -> 1-based idx

    # ----- collect Y+1 batters and their ages -----
    te = test_df.copy()
    te = te[te["season"].astype(int) == int(val_year)]
    if te.empty:
        return pd.DataFrame(columns=[
            "batter_id", "season", "pred_ev_mean", "pred_ev_p05", "pred_ev_p95", "seen_in_train"
        ])

    # mean age per batter in Y+1
    age_by_batter = (
        te.groupby("batter_id", as_index=False)["age"]
          .mean()
          .rename(columns={"age": "age_mean"})
    )

    rows = []
    for _, row in age_by_batter.iterrows():
        bid = int(row["batter_id"])
        age = float(row["age_mean"])

        age_c  = age - float(age_center)
        age_c2 = age_c * age_c

        # Batter random effect draws:
        # - If model has b_batter and batter is seen: use per-batter draws.
        # - Else if model has tau_batter (partial pooling present): integrate a new RE for unseen batter.
        # - Else (no pooling model): set to zeros.
        if (b_batter is not None) and (bid in idx_map):
            b_idx = idx_map[bid]  # 1-based
            b_draws = b_batter[:, b_idx - 1]
            seen = True
        else:
            seen = (bid in idx_map)
            if tau_bat is not None:
                # integrate unseen batter effect; or seen batter with no stored draws (rare)
                b_draws = rng.normal(loc=0.0, scale=tau_bat, size=ndraws)
            else:
                # no pooling: no batter effect at all
                b_draws = np.zeros(ndraws, dtype=float)

        # Trend is always season_t = 0 at Y+1 (reference-centered fold)
        mu_draws = (
            alpha
            + b_draws
            + beta_t  * 0.0
            + beta_a1 * age_c
            + beta_a2 * age_c2
        )

        p05, mean, p95 = np.percentile(mu_draws, [5, 50, 95])
        rows.append({
            "batter_id": bid,
            "season": int(val_year),
            "pred_ev_mean": float(mean),
            "pred_ev_p05": float(p05),
            "pred_ev_p95": float(p95),
            "seen_in_train": bool(seen),
        })

    out = (
        pd.DataFrame(rows)
        .sort_values(["seen_in_train", "batter_id"])
        .reset_index(drop=True)
    )
    return out