"""
Models Package — ML models for Kenya Economic Pulse.
"""

from .clustering import CountyClustering
from .forecasting import HoltWintersForecaster, ARIMAForecaster
from .regression import train_poverty_model, train_youth_model
from .registry import ModelRegistry, ModelMetadata, get_registry
from .validation import (
    backtest_regressor,
    backtest_forecaster,
    cross_validate_regressor,
    permutation_importance,
    prediction_intervals_bootstrap,
    conformal_prediction,
    regression_metrics,
    forecasting_metrics,
    BacktestSummary,
)

__all__ = [
    # Core models
    "CountyClustering",
    "HoltWintersForecaster",
    "ARIMAForecaster",
    "train_poverty_model",
    "train_youth_model",
    # Registry
    "ModelRegistry",
    "ModelMetadata",
    "get_registry",
    # Validation
    "backtest_regressor",
    "backtest_forecaster",
    "cross_validate_regressor",
    "permutation_importance",
    "prediction_intervals_bootstrap",
    "conformal_prediction",
    "regression_metrics",
    "forecasting_metrics",
    "BacktestSummary",
]