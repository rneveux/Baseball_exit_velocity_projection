# src/modeling/runner.py
from __future__ import annotations

import shutil

import pandas as pd
from cmdstanpy import CmdStanModel

from ..cleaning import clean_ev
from ..split_data import make_time_splits
from .builder import EVStanDataBuilder
from .registry import MODEL_CONFIGS, resolve_stan_path
from .utils_io import (
    default_run_dir,
    ensure_dir,
    dump_json,
    save_parquet,
    summarize_fit_to_csv,
    write_diagnostics,
)


def fit_one_fold(
    df_all: pd.DataFrame,
    *,
    model_key: str,
    stan_dir: str,
    val_year: int,
    save_root: str = "runs",
    remove_bunts: bool = True,
    ev_min: float = 20.0,
    ev_cap: float = 125.0,
    age_center: float = 27.0,
    chains: int = 4,
    iter_warmup: int = 1000,
    iter_sampling: int = 1000,
    adapt_delta: float = 0.99,
    max_treedepth: int = 12,
    seed: int = 42,
    tag = None,
    save_full_summary: bool = True,
):
    """
    Run a single time-split CV fold:
      - Train: seasons <= (val_year - 1)
      - Test : season == val_year
      - Build & sample Stan model for the requested configuration
      - Save artifacts under runs/<model>_Y<year>_<timestamp>[_tag]/
    Returns: (fit, stan_data, aux, (train_df, test_df), run_dir)
    """
    cfg = MODEL_CONFIGS.get(model_key)
    if cfg is None:
        raise ValueError(f"Unknown model key: {model_key}")

    stan_path = resolve_stan_path(stan_dir, model_key)

    # Clean then split
    df = df_all.copy()
    if "level_abbr" in df.columns:
        df["level_abbr"] = df["level_abbr"].astype(str).str.lower().str.strip()
    df_clean, clean_rpt = clean_ev(df, remove_bunts=remove_bunts, ev_min=ev_min, ev_cap=ev_cap)
    splits = make_time_splits(df_clean, start_val_year=val_year, end_val_year=val_year)
    train_df, test_df = splits[val_year]

    # Build Stan data with fold-specific centering (reference = val_year)
    builder = EVStanDataBuilder(
        season_reference=val_year,
        age_center=age_center,
        include_pitcher=cfg.include_pitcher,
        include_year_re=cfg.include_year_re,
        include_pitch_context=cfg.include_pitch_context,
        include_level_by_year=cfg.include_level_by_year,
    )
    stan_data, aux = builder.build(train_df)

    # Compile and sample
    model = CmdStanModel(stan_file=str(stan_path))
    fit = model.sample(
        data=stan_data,
        chains=chains,
        iter_warmup=iter_warmup,
        iter_sampling=iter_sampling,
        seed=seed,
        adapt_delta=adapt_delta,
        max_treedepth=max_treedepth,
        refresh=1,
        show_progress=True,
        parallel_chains=chains,
    )

    # Save artifacts
    run_dir = default_run_dir(save_root, model_key, val_year, tag=tag)
    ensure_dir(run_dir)
    # Config dump
    config_dump = {
        "model_key": model_key,
        "stan_file": str(stan_path),
        "val_year": int(val_year),
        "age_center": float(age_center),
        "include_pitcher": cfg.include_pitcher,
        "include_year_re": cfg.include_year_re,
        "include_pitch_context": cfg.include_pitch_context,
        "include_level_by_year": cfg.include_level_by_year,
        "remove_bunts": bool(remove_bunts),
        "ev_min": float(ev_min),
        "ev_cap": float(ev_cap),
        "chains": int(chains),
        "iter_warmup": int(iter_warmup),
        "iter_sampling": int(iter_sampling),
        "adapt_delta": float(adapt_delta),
        "max_treedepth": int(max_treedepth),
        "seed": int(seed),
        "cleaning_report": clean_rpt,
    }
    dump_json(config_dump, run_dir / "config.json")
    # Save stan data + aux
    dump_json({k: v for k, v in stan_data.items() if k not in {"Xpg", "Xhand"}}, run_dir / "stan_data.json")
    if "Xpg" in stan_data:
        # Save large matrices separately if present
        save_parquet(pd.DataFrame(stan_data["Xpg"]), run_dir / "Xpg.parquet")
        save_parquet(pd.DataFrame(stan_data["Xhand"]), run_dir / "Xhand.parquet")
    dump_json({k: v for k, v in aux.items() if k != "agg"}, run_dir / "aux.json")
    save_parquet(aux["agg"], run_dir / "aggregated_train.parquet")

    # Summaries
    core_path = run_dir / "summary_core.csv"
    full_path = run_dir / "summary_full.csv" if save_full_summary else None
    summarize_fit_to_csv(fit, cfg.core_params, core_path, full_path)

    # Diagnostics
    write_diagnostics(fit, run_dir / "diagnostics.txt")

    # Copy CmdStan CSVs (chain outputs) for completeness
    csv_dir = run_dir / "cmdstan_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for i, csv in enumerate(fit.runset.csv_files, start=1):
        try:
            shutil.copy(csv, csv_dir / f"chain_{i}.csv")
        except Exception:
            pass

    return fit, stan_data, aux, (train_df, test_df), run_dir