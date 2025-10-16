# src/modeling/registry.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelConfig:
    key: str
    stan_file: str
    include_pitcher: bool = False
    include_year_re: bool = False
    include_pitch_context: bool = False
    include_level_by_year: bool = False
    # Which parameter names to highlight in the "core" summary CSV
    core_params: Optional[list[str]] = None


# Registry of models used in the report
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # M0: base — batter RE, trend, age+age^2, level offsets
    "M0": ModelConfig(
        key="M0",
        stan_file="m0_base.stan",
        include_pitcher=False,
        include_year_re=False,
        include_pitch_context=False,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "sigma"],
    ),
    # Ablations of M0
    # - No pooling (remove batter random effects)
    "M0_NOPool": ModelConfig(
        key="M0_NOPool",
        stan_file="m0_nopool.stan",
        include_pitcher=False,
        include_year_re=False,
        include_pitch_context=False,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "sigma"],
    ),
    # M1: M0 + pitcher random intercepts
    "M1": ModelConfig(
        key="M1",
        stan_file="m1_pitcher.stan",
        include_pitcher=True,
        include_year_re=False,
        include_pitch_context=False,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "tau_pitcher", "sigma"],
    ),
    # M2: M0 + year RE
    "M2": ModelConfig(
        key="M2",
        stan_file="m2_year.stan",
        include_pitcher=False,
        include_year_re=True,
        include_pitch_context=False,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "tau_year", "sigma"],
    ),
    # M3: M2 + pitch context fixed effects
    "M3": ModelConfig(
        key="M3",
        stan_file="m3_year_pitchctx.stan",
        include_pitcher=False,
        include_year_re=True,
        include_pitch_context=True,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "tau_year", "sigma"],
    ),
    # M4: M2 + level-by-year random refinement
    "M4": ModelConfig(
        key="M4",
        stan_file="m4_year_levelbyyear.stan",
        include_pitcher=False,
        include_year_re=True,
        include_pitch_context=False,
        include_level_by_year=True,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "tau_year", "sigma"],
    ),
    # M5: M1 + year RE (batter & pitcher RE + year RE)
    "M5": ModelConfig(
        key="M5",
        stan_file="m5_pitcher_year.stan",
        include_pitcher=True,
        include_year_re=True,
        include_pitch_context=False,
        include_level_by_year=False,
        core_params=["alpha", "beta_t", "beta_age1", "beta_age2", "tau_pitcher", "tau_year", "sigma"],
    ),
}


def resolve_stan_path(stan_dir: str | Path, model_key: str) -> Path:
    cfg = MODEL_CONFIGS.get(model_key)
    if cfg is None:
        raise ValueError(f"Unknown model key: {model_key}")
    path = Path(stan_dir) / cfg.stan_file
    if not path.exists():
        raise FileNotFoundError(f"Stan file not found: {path}")
    return path
