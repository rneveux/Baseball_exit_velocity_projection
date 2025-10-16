# src/modeling/utils_io.py
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


class _NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, )):
            return int(obj)
        if isinstance(obj, (np.floating, )):
            return float(obj)
        if isinstance(obj, (np.ndarray, )):
            return obj.tolist()
        return super().default(obj)


def ensure_dir(p):
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def dump_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder)


def save_parquet(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)


def summarize_fit_to_csv(fit, core_params, out_core_csv,
                         out_full_csv = None) -> pd.DataFrame:
    """
    Saves CmdStanPy fit.summary() to CSVs.
    core_params: if provided, save these rows to out_core_csv; otherwise save all there.
    out_full_csv: if provided, save the full summary to this path as well.
    Returns the DataFrame of the "core" summary that was written to out_core_csv.
    """
    summ = fit.summary()
    if core_params:
        core = summ.loc[summ.index.intersection(core_params)]
        if core.empty:
            core = summ
    else:
        core = summ
    Path(out_core_csv).parent.mkdir(parents=True, exist_ok=True)
    core.to_csv(out_core_csv)
    if out_full_csv is not None:
        Path(out_full_csv).parent.mkdir(parents=True, exist_ok=True)
        summ.to_csv(out_full_csv)
    return core


def write_diagnostics(fit, out_path) -> None:
    """
    Writes a small diagnostics text. For deep diagnostics, users can inspect CmdStan CSVs.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("CmdStanPy sampling diagnostics\n")
    try:
        lines.append(f"Num chains: {fit.num_chains}\n")
        lines.append(f"Num draws sampling per chain: {fit.num_draws_sampling}\n")
        lines.append(f"Num draws warmup per chain: {fit.num_draws_warmup}\n")
        lines.append(f"Max treedepth hits per chain: {fit.diagnose_all()['max_depth__count'] if hasattr(fit, 'diagnose_all') else 'n/a'}\n")
    except Exception:
        pass
    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def default_run_dir(base, model_key: str, val_year: int, tag = None):
    base = Path(base)
    t = timestamp_tag()
    name = f"{model_key}_Y{val_year}_{t}"
    if tag:
        name += f"_{tag}"
    return base / name