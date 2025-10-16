# src/modeling/builder.py
from __future__ import annotations

import numpy as np
import pandas as pd

from ..cleaning import clean_ev


def _norm_level(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.strip()


def _prep_levels(series: pd.Series):
    lev = _norm_level(series).fillna("")
    uniq = pd.Index(lev.unique())
    ordered = (["mlb"] if "mlb" in uniq else []) + [x for x in uniq if x != "mlb"]
    to_idx = {lv: i + 1 for i, lv in enumerate(ordered)}
    return lev.map(to_idx).to_numpy(np.int32), to_idx


class EVStanDataBuilder:
    """
    Prepare Stan data dicts for EV hierarchical models.

    Options toggle what indices/designs to include:
      - include_pitcher: adds pitcher random intercepts (group by pitcher)
      - include_year_re: year random effects (adds year_idx)
      - include_pitch_context: fixed effects for pitch_group & handedness (mean-centered)
      - include_level_by_year: level-by-year random deviations (needs year_idx)
    """

    def __init__(
        self,
        *,
        season_reference: int,
        age_center: float = 27.0,
        include_pitcher: bool = False,
        include_year_re: bool = False,
        include_pitch_context: bool = False,
        include_level_by_year: bool = False,
    ):
        self.season_reference = int(season_reference)
        self.age_center = float(age_center)
        self.include_pitcher = include_pitcher
        self.include_year_re = include_year_re
        self.include_pitch_context = include_pitch_context
        self.include_level_by_year = include_level_by_year

        # fixed orders for context (if used)
        self.pg_order = ["FB", "OS", "BB"]
        self.hand_order = ["R_vs_R", "R_vs_L", "L_vs_R", "L_vs_L"]

    def _aggregate(self, df: pd.DataFrame, include_pitcher: bool, include_pitch_context: bool) -> pd.DataFrame:
        keys = ["batter_id", "season", "level_abbr"]
        if include_pitcher:
            keys.insert(1, "pitcher_id")  # (batter_id, pitcher_id, season, level)
        if include_pitch_context:
            # preserve context at aggregation time so we can build Xpg/Xhand later
            keys += ["pitch_group", "hand_pair"]
        g = df.groupby(keys, dropna=False, as_index=False).agg(
            ybar=("exit_velo", "mean"),
            n_obs=("exit_velo", "size"),
            age=("age", "mean"),
        )
        return g

    @staticmethod
    def _collapse_switch_to_opposite(bat_hand: pd.Series, pit_hand: pd.Series) -> pd.Series:
        # Switch hitters: vs R => bat L; vs L => bat R
        eff = np.where(bat_hand.values == "S",
                       np.where(pit_hand.values == "R", "L", "R"),
                       bat_hand.values)
        return pd.Series(eff, index=bat_hand.index)

    def _build_context_design(self, train_df: pd.DataFrame, agg: pd.DataFrame):
        # IDs for aggregated rows
        pg_to_idx = {v: i + 1 for i, v in enumerate(self.pg_order)}
        hand_to_idx = {v: i + 1 for i, v in enumerate(self.hand_order)}

        # Ensure required columns exist
        need = ["pitch_group", "batter_hand", "pitcher_hand"]
        for c in need:
            if c not in train_df.columns:
                raise ValueError(f"Missing '{c}' for pitch context design.")

        # Build hand_pair for train_df (for weights)
        eff_bat_tr = self._collapse_switch_to_opposite(train_df["batter_hand"], train_df["pitcher_hand"])
        tr_mlb = train_df[train_df["level_abbr"].str.lower().eq("mlb")].copy()
        tr_mlb["hand_pair"] = self._collapse_switch_to_opposite(tr_mlb["batter_hand"], tr_mlb["pitcher_hand"]) + "_vs_" + tr_mlb["pitcher_hand"]

        # Map ids for agg rows
        pg_id = agg["pitch_group"].map(pg_to_idx).astype(np.int32).to_numpy()
        hand_id = agg["hand_pair"].map(hand_to_idx).astype(np.int32).to_numpy()

        # Mean-centering weights from TRAIN MLB rows only
        w_pg = (tr_mlb.groupby("pitch_group")["exit_velo"].size()
                      .reindex(self.pg_order, fill_value=0).to_numpy(dtype=float))
        w_pg = w_pg / max(w_pg.sum(), 1.0)

        w_hand = (tr_mlb.groupby("hand_pair")["exit_velo"].size()
                        .reindex(self.hand_order, fill_value=0).to_numpy(dtype=float))
        w_hand = w_hand / max(w_hand.sum(), 1.0)

        N = len(agg)
        K_pg, K_hand = len(self.pg_order), len(self.hand_order)
        Xpg = np.zeros((N, K_pg - 1), dtype=np.float32)     # drop baseline (FB)
        Xhand = np.zeros((N, K_hand - 1), dtype=np.float32) # drop baseline (R_vs_R)
        for k in range(2, K_pg + 1):
            Xpg[:, k - 2] = (pg_id == k).astype(np.float32) - w_pg[k - 1]
        for h in range(2, K_hand + 1):
            Xhand[:, h - 2] = (hand_id == h).astype(np.float32) - w_hand[h - 1]

        return {
            "K_pg": int(K_pg),
            "K_hand": int(K_hand),
            "Xpg": Xpg,
            "Xhand": Xhand,
            "pg_levels": self.pg_order,
            "hand_levels": self.hand_order,
            "w_pg": w_pg.tolist(),
            "w_hand": w_hand.tolist(),
        }

    def build(self, train_df_raw: pd.DataFrame):
        """
        Returns:
          stan_data: dict to feed Stan (keys depend on options)
          aux:       dict with useful side info (agg df, maps, etc.)
        """
        # Normalize & clean (use same defaults as baselines)
        df = train_df_raw.copy()
        
        df_clean, _ = clean_ev(df, remove_bunts=True, ev_min=20.0, ev_cap=125.0)

        # Required base columns
        need = ["exit_velo", "season", "age", "batter_id", "level_abbr"]
        if self.include_pitcher:
            need.append("pitcher_id")
        if self.include_pitch_context:
            need.extend(["pitch_group", "batter_hand", "pitcher_hand"])
        for c in need:
            if c not in df_clean.columns:
                raise ValueError(f"Missing '{c}' in training data.")

        # If pitch context is requested, we must create hand_pair before aggregating
        if self.include_pitch_context:
            eff_bat = self._collapse_switch_to_opposite(df_clean["batter_hand"], df_clean["pitcher_hand"])
            df_clean["hand_pair"] = eff_bat + "_vs_" + df_clean["pitcher_hand"]

        # Aggregate to cells
        agg = self._aggregate(
            df_clean,
            include_pitcher=self.include_pitcher,
            include_pitch_context=self.include_pitch_context,
        )

        # Numerics (season center, age poly)
        agg["season_t"] = pd.to_numeric(agg["season"], errors="coerce").astype("Int64") - self.season_reference
        agg["age_c"] = agg["age"] - self.age_center
        agg["age_c2"] = agg["age_c"] ** 2

        # Indices: batter, optionally pitcher
        bat_ids = pd.to_numeric(agg["batter_id"], errors="coerce").astype("Int64")
        bat_levels = pd.Index(np.sort(bat_ids.dropna().unique()))
        to_b = pd.Series(np.arange(1, len(bat_levels) + 1, dtype=np.int32), index=bat_levels)
        batter_idx = bat_ids.map(to_b).fillna(0).astype(np.int32).to_numpy()
        keep = batter_idx > 0
        agg = agg.loc[keep].reset_index(drop=True)
        batter_idx = batter_idx[keep]

        if self.include_pitcher:
            pit_ids = pd.to_numeric(agg["pitcher_id"], errors="coerce").astype("Int64")
            pit_levels = pd.Index(np.sort(pit_ids.dropna().unique()))
            to_p = pd.Series(np.arange(1, len(pit_levels) + 1, dtype=np.int32), index=pit_levels)
            pitcher_idx = pit_ids.map(to_p).fillna(0).astype(np.int32).to_numpy()
            keep2 = pitcher_idx > 0
            agg = agg.loc[keep2].reset_index(drop=True)
            batter_idx = batter_idx[keep2]
            pitcher_idx = pitcher_idx[keep2]
        else:
            pit_levels = pd.Index([])
            pitcher_idx = None

        # Year index (if needed)
        if self.include_year_re or self.include_level_by_year:
            years = pd.Index(np.sort(pd.to_numeric(agg["season"], errors="coerce").dropna().unique().astype(int)))
            to_y = pd.Series(np.arange(1, len(years) + 1, dtype=np.int32), index=years)
            year_idx = pd.to_numeric(agg["season"], errors="coerce").astype("Int64").map(to_y).astype(np.int32).to_numpy()
        else:
            years = pd.Index([])
            year_idx = None

        # Levels (MLB baseline = 1)
        level_id, level_map = _prep_levels(agg["level_abbr"])

        # Base data
        N = len(agg)
        inv_sqrt_n = 1.0 / np.sqrt(agg["n_obs"].to_numpy(np.float32))
        stan_data = {
            "N": int(N),
            "ybar": agg["ybar"].to_numpy(np.float32),
            "inv_sqrt_n": inv_sqrt_n.astype(np.float32),
            "season_t": agg["season_t"].to_numpy(np.float32),
            "age_c": agg["age_c"].to_numpy(np.float32),
            "age_c2": agg["age_c2"].to_numpy(np.float32),
            "B": int(len(bat_levels)),
            "batter_idx": batter_idx,
            "L": int(len(level_map)),
            "level_id": level_id.astype(np.int32),
        }
        if self.include_pitcher:
            stan_data.update({
                "P": int(len(pit_levels)),
                "pitcher_idx": pitcher_idx,
            })
        if self.include_year_re or self.include_level_by_year:
            stan_data.update({
                "Y": int(len(years)),
                "year_idx": year_idx,
            })

        # Pitch context designs (if requested)
        aux_context = {}
        if self.include_pitch_context:
            if "pitch_group" not in agg.columns or "hand_pair" not in agg.columns:
                raise ValueError("Aggregation must preserve 'pitch_group' and 'hand_pair' when include_pitch_context=True.")
            ctx = self._build_context_design(df_clean, agg)
            stan_data.update({
                "K_pg": ctx["K_pg"],
                "K_hand": ctx["K_hand"],
                "Xpg": ctx["Xpg"],
                "Xhand": ctx["Xhand"],
            })
            aux_context = {
                "pg_levels": ctx["pg_levels"],
                "hand_levels": ctx["hand_levels"],
                "w_pg": ctx["w_pg"],
                "w_hand": ctx["w_hand"],
            }

        aux = {
            "agg": agg,
            "bat_levels": bat_levels.to_list(),
            "pit_levels": pit_levels.to_list(),
            "years": years.to_list(),
            "level_map": level_map,
        }
        aux.update(aux_context)
        return stan_data, aux
