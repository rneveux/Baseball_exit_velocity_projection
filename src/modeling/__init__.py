# src/modeling/__init__.py
"""
Modeling package for Exit Velocity projections.

Exports:
- EVStanDataBuilder: prepare Stan data dictionaries for model variants
- fit_one_fold: run a time-split CV fold and save artifacts
- MODEL_CONFIGS: registry of model variants (M0..M5)
- predict_yplus1_mlb: produce Y+1 MLB predictions
"""
from .builder import EVStanDataBuilder
from .runner import fit_one_fold
from .registry import MODEL_CONFIGS
from .predict import predict_yplus1_mlb

__all__ = ["EVStanDataBuilder", "fit_one_fold", "MODEL_CONFIGS", "predict_yplus1_mlb"]