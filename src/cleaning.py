import numpy as np
import pandas as pd

def clean_ev(
    df: pd.DataFrame,
    *,
    remove_bunts: bool = True,
    ev_min: float = 20.0,
    ev_cap: float = 125.0,
):
    """
    Minimal cleanup for exit velocity modeling.
    Returns (clean_df, report_dict).
    """
    df = df.copy()
    n0 = len(df)
    report = {"n_input": n0, "drops": {}, "caps": {}, "weights": {}}

    before = len(df)
    df = df.dropna(subset=["exit_velo"])
    report["drops"]["missing_EV"] = before - len(df)

    if remove_bunts and "hit_type" in df.columns:
        before = len(df)
        df = df[df["hit_type"] != "bunt"]
        report["drops"]["bunts"] = before - len(df)

    if ev_min:
        before = len(df)
        df = df[df["exit_velo"] >= ev_min]
        report["drops"]["ev_below_min"] = before - len(df)

    if ev_cap:
        before_vals = df["exit_velo"].to_numpy()
        report["caps"]["ev_top_code"] = int((before_vals > ev_cap).sum())
        df.loc[:, "exit_velo"] = np.minimum(df["exit_velo"], ev_cap)

    report["n_output"] = len(df)
    report["retention_rate"] = round(len(df) / max(1, n0), 4)
    return df.reset_index(drop=True), report
