"""
Tests for ML models module.
"""

import pytest
import pandas as pd
import numpy as np
import shutil
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor

from src.models.clustering import CountyClustering
from src.models.forecasting import HoltWintersForecaster, ARIMAForecaster
from src.models.regression import train_poverty_model, train_youth_model
from src.models.validation import (
    backtest_regressor,
    backtest_forecaster,
    regression_metrics,
    forecasting_metrics,
    conformal_prediction,
)
from src.models.registry import ModelRegistry, ModelMetadata


class TestClustering:
    """Tests for county clustering."""

    def test_county_clustering_returns_df(self, sample_county_data):
        """Clustering should return DataFrame with cluster labels."""
        clusterer = CountyClustering(n_clusters=3)
        result = clusterer.fit_predict(sample_county_data)
        assert isinstance(result, pd.DataFrame)
        assert "Cluster_Label" in result.columns
        assert len(result) == len(sample_county_data)

    def test_county_clustering_correct_number(self, sample_county_data):
        """Should have correct number of clusters."""
        n_clusters = 3
        clusterer = CountyClustering(n_clusters=n_clusters)
        result = clusterer.fit_predict(sample_county_data)
        unique_clusters = result["Cluster_Label"].nunique()
        assert unique_clusters == n_clusters


class TestForecasting:
    """Tests for forecasting models."""

    def test_holt_winters_forecast_length(self):
        """Holt-Winters should forecast correct horizon."""
        series = pd.Series(np.random.randn(20))
        forecaster = HoltWintersForecaster()
        forecaster.fit(series.values)
        forecast = forecaster.forecast(5)
        assert len(forecast) == 5

    def test_arima_forecast_length(self):
        """ARIMA should forecast correct horizon."""
        series = pd.Series(np.random.randn(20))
        forecaster = ARIMAForecaster()
        forecaster.fit(series.values)
        forecast = forecaster.forecast(5)
        assert len(forecast[0]) == 5

    def test_arima_confidence_intervals(self):
        """ARIMA should return confidence intervals."""
        series = pd.Series(np.random.randn(20))
        forecaster = ARIMAForecaster()
        forecaster.fit(series.values)
        mean, lo, hi = forecaster.forecast(5, alpha=0.2)
        assert len(lo) == 5
        assert len(hi) == 5
        assert np.all(lo <= hi)


class TestRegression:
    """Tests for regression models."""

    def test_train_poverty_model_returns_dict(self, sample_mobile_money_data):
        """train_poverty_model should return dict with expected keys."""
        result = train_poverty_model(sample_mobile_money_data)
        assert isinstance(result, dict)
        assert "results" in result
        assert "best_r2" in result
        assert "importance" in result
        assert "predictions" in result

    def test_train_youth_model_returns_dict(self, sample_youth_unemployment_data):
        """train_youth_model should return dict with expected keys."""
        result = train_youth_model(sample_youth_unemployment_data)
        assert isinstance(result, dict)
        assert "model" in result
        assert "r2" in result
        assert "importance" in result


class TestValidation:
    """Tests for model validation functions."""

    def test_regression_metrics_returns_dict(self):
        """regression_metrics should return dict with expected keys."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
        metrics = regression_metrics(y_true, y_pred)
        assert "r2" in metrics
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "mape" in metrics

    def test_forecasting_metrics_returns_dict(self):
        """forecasting_metrics should return dict with expected keys."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
        metrics = forecasting_metrics(y_true, y_pred)
        assert "r2" in metrics
        assert "mae" in metrics
        assert "directional_accuracy" in metrics

    def test_backtest_regressor_returns_summary(self, sample_macro_data):
        """backtest_regressor should return BacktestSummary."""
        model = GradientBoostingRegressor(n_estimators=10, random_state=42)
        X = sample_macro_data[["GDP Growth (%)"]].fillna(0)
        y = sample_macro_data["Inflation Rate (%)"]
        result = backtest_regressor(model, X, y, n_splits=3)
        assert result.n_folds == 3
        assert len(result.metrics_mean) > 0
        assert len(result.fold_results) == 3

    def test_backtest_forecaster_returns_summary(self):
        """backtest_forecaster should return BacktestSummary."""
        series = pd.Series(np.random.randn(20))
        result = backtest_forecaster(
            HoltWintersForecaster, series, n_splits=3, forecast_horizon=1
        )
        assert result.n_folds == 3
        assert len(result.metrics_mean) > 0

    def test_conformal_prediction_bounds(self):
        """Conformal prediction should return valid bounds."""
        X = pd.DataFrame({"x1": np.random.randn(50), "x2": np.random.randn(50)})
        y = pd.Series(np.random.randn(50))
        model = GradientBoostingRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)
        X_test = pd.DataFrame({"x1": np.random.randn(10), "x2": np.random.randn(10)})
        lower, upper = conformal_prediction(model, X, y, X_test, alpha=0.1)
        assert len(lower) == 10
        assert len(upper) == 10
        assert np.all(lower <= upper)


class TestModelRegistry:
    """Tests for model registry."""

    @pytest.fixture(autouse=True)
    def cleanup_registry(self):
        """Clean up registry directory after each test."""
        yield
        # Clean up registry directory (ignore errors on Windows due to file locking)
        registry_dir = Path(__file__).parents[1] / "models" / "registry"
        if registry_dir.exists():
            try:
                shutil.rmtree(registry_dir, ignore_errors=True)
            except (PermissionError, OSError):
                pass  # Windows file locking, ignore

    def test_registry_initialization(self):
        """ModelRegistry should initialize correctly."""
        registry = ModelRegistry()
        assert registry.registry_dir.exists()

    def test_registry_register_and_load(self):
        """Should be able to register and load a model."""
        registry = ModelRegistry()
        model = GradientBoostingRegressor(n_estimators=10, random_state=42)
        X = pd.DataFrame({"x1": np.random.randn(20)})
        y = pd.Series(np.random.randn(20))
        model.fit(X, y)

        meta = registry.register(
            model=model,
            name="test_model_register",
            task="regression",
            target="y",
            features=["x1"],
            params={"n_estimators": 10},
            metrics={"r2": 0.8},
            X_train=X,
            y_train=y,
        )

        assert isinstance(meta, ModelMetadata)
        assert meta.name == "test_model_register"
        assert meta.version == "1.0.0"

        # Load back
        loaded_model, loaded_meta = registry.load("test_model_register", "1.0.0")
        assert loaded_meta.name == meta.name
        assert loaded_meta.version == meta.version

    def test_registry_list_models(self):
        """Should be able to list model versions."""
        registry = ModelRegistry()
        model = GradientBoostingRegressor(n_estimators=10, random_state=42)
        X = pd.DataFrame({"x1": np.random.randn(20)})
        y = pd.Series(np.random.randn(20))
        model.fit(X, y)

        registry.register(
            model=model,
            name="test_list_models",
            task="regression",
            target="y",
            features=["x1"],
            params={"n_estimators": 10},
            metrics={"r2": 0.8},
            X_train=X,
            y_train=y,
        )

        versions = registry.list_models("test_list_models")
        assert "1.0.0" in versions

    def test_registry_compare_versions(self):
        """Should be able to compare model versions."""
        registry = ModelRegistry()
        for i in range(2):
            model = GradientBoostingRegressor(n_estimators=10 + i*5, random_state=42)
            X = pd.DataFrame({"x1": np.random.randn(20)})
            y = pd.Series(np.random.randn(20))
            model.fit(X, y)
            registry.register(
                model=model,
                name="test_compare_versions",
                task="regression",
                target="y",
                features=["x1"],
                params={"n_estimators": 10 + i*5},
                metrics={"r2": 0.8 + i*0.05},
                X_train=X,
                y_train=y,
            )

        versions = registry.list_models("test_compare_versions")
        assert len(versions) == 2
        df = registry.compare_versions("test_compare_versions", versions)
        assert len(df) == 2
        assert "version" in df.columns
        assert "r2" in df.columns