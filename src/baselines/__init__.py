# baselines/__init__.py
"""
Baselines package for exit velocity projections.

Exports:
- run_baseline_mean                        (Baseline-0: MLB-wide mean)
- run_baseline_lastmlb_or_minor_plus_delta (Baseline-1: last MLB or minors + delta)
"""

from .mean_baselines import (
    run_baseline_mean,
    run_baseline_lastmlb_or_minor_plus_delta,
)

__all__ = [
    "run_baseline_mean",
    "run_baseline_lastmlb_or_minor_plus_delta",
]