"""
Model Registry — MLflow-backed model versioning, metadata, and lineage tracking.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

logger = logging.getLogger(__name__)

REGISTRY_DIR = Path(__file__).parents[2] / "models" / "registry"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{REGISTRY_DIR}/mlflow.db")


@dataclass
class ModelMetadata:
    """Complete metadata for a registered model."""
    name: str
    version: str
    model_type: str  # "sklearn", "statsmodels", "custom"
    task: str  # "regression", "forecasting", "clustering", "anomaly"
    target: str
    features: list[str]
    params: dict[str, Any]
    metrics: dict[str, float]
    data_hash: str
    data_shape: tuple[int, int]
    trained_at: str
    trained_by: str = "unknown"
    description: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelMetadata:
        return cls(**d)


@dataclass
class ModelArtifact:
    """Model artifact with metadata."""
    metadata: ModelMetadata
    model_path: Path
    signature: Any = None  # mlflow ModelSignature


class ModelRegistry:
    """MLflow-backed model registry with local filesystem fallback."""

    def __init__(self, tracking_uri: str | None = None, registry_dir: Path | None = None):
        self.registry_dir = registry_dir or REGISTRY_DIR
        self.registry_dir.mkdir(parents=True, exist_ok=True)

        uri = tracking_uri or MLFLOW_TRACKING_URI
        mlflow.set_tracking_uri(uri)
        logger.info(f"ModelRegistry initialized with tracking URI: {uri}")

    def _generate_version(self, name: str) -> str:
        """Generate semantic version based on existing models."""
        existing = self.list_models(name)
        if not existing:
            return "1.0.0"

        versions = []
        for v in existing:
            try:
                parts = list(map(int, v.split(".")))
                versions.append(parts)
            except ValueError:
                continue

        if not versions:
            return "1.0.0"

        latest = max(versions)
        return f"{latest[0]}.{latest[1]}.{latest[2] + 1}"

    def _hash_data(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None) -> str:
        """Generate deterministic hash of training data."""
        hasher = hashlib.sha256()
        if isinstance(X, pd.DataFrame):
            hasher.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
        else:
            hasher.update(np.asarray(X).tobytes())
        if y is not None:
            if isinstance(y, pd.Series):
                hasher.update(pd.util.hash_pandas_object(y, index=True).values.tobytes())
            else:
                hasher.update(np.asarray(y).tobytes())
        return hasher.hexdigest()[:16]

    def register(
        self,
        model: BaseEstimator,
        name: str,
        task: str,
        target: str,
        features: list[str],
        params: dict[str, Any],
        metrics: dict[str, float],
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray | None = None,
        description: str = "",
        tags: dict[str, str] | None = None,
        model_type: str = "sklearn",
    ) -> ModelMetadata:
        """
        Register a trained model with full metadata.

        Args:
            model: Fitted estimator
            name: Model name (e.g., "poverty_gbm", "gdp_arima")
            task: "regression", "forecasting", "clustering", "anomaly"
            target: Target variable name
            features: List of feature names
            params: Model hyperparameters
            metrics: Evaluation metrics (e.g., {"r2": 0.904, "mae": 1.43})
            X_train: Training features
            y_train: Training targets
            description: Human-readable description
            tags: Additional tags
            model_type: "sklearn", "statsmodels", "custom"

        Returns:
            ModelMetadata with assigned version
        """
        version = self._generate_version(name)
        data_hash = self._hash_data(X_train, y_train)

        metadata = ModelMetadata(
            name=name,
            version=version,
            model_type=model_type,
            task=task,
            target=target,
            features=features,
            params=params,
            metrics=metrics,
            data_hash=data_hash,
            data_shape=(len(X_train), len(features)) if hasattr(X_train, "__len__") else (0, 0),
            trained_at=datetime.utcnow().isoformat() + "Z",
            description=description,
            tags=tags or {},
        )

        # Save to MLflow
        try:
            with mlflow.start_run(run_name=f"{name}_v{version}") as run:
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                mlflow.set_tags({
                    "model_name": name,
                    "model_version": version,
                    "task": task,
                    "target": target,
                    "data_hash": data_hash,
                    **(tags or {}),
                })

                if model_type == "sklearn":
                    mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=name)
                elif model_type == "statsmodels":
                    # Save as pickle artifact
                    model_path = self.registry_dir / name / version / "model.pkl"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(model_path, "wb") as f:
                        pickle.dump(model, f)
                    mlflow.log_artifact(str(model_path), artifact_path="model")
                else:
                    # Generic pickle
                    model_path = self.registry_dir / name / version / "model.pkl"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(model_path, "wb") as f:
                        pickle.dump(model, f)
                    mlflow.log_artifact(str(model_path), artifact_path="model")

                # Save metadata as JSON
                meta_path = self.registry_dir / name / version / "metadata.json"
                meta_path.parent.mkdir(parents=True, exist_ok=True)
                with open(meta_path, "w") as f:
                    json.dump(metadata.to_dict(), f, indent=2)

            logger.info(f"Registered {name} v{version} to MLflow")
        except Exception as e:
            logger.warning(f"MLflow registration failed, using local fallback: {e}")
            self._local_fallback_save(model, metadata)

        return metadata

    def _local_fallback_save(self, model: BaseEstimator, metadata: ModelMetadata) -> None:
        """Save model locally when MLflow unavailable."""
        model_dir = self.registry_dir / metadata.name / metadata.version
        model_dir.mkdir(parents=True, exist_ok=True)

        with open(model_dir / "model.pkl", "wb") as f:
            pickle.dump(model, f)

        with open(model_dir / "metadata.json", "w") as f:
            json.dump(metadata.to_dict(), f, indent=2)

        logger.info(f"Saved {metadata.name} v{metadata.version} locally to {model_dir}")

    def load(self, name: str, version: str | None = None) -> tuple[BaseEstimator, ModelMetadata]:
        """
        Load a registered model.

        Args:
            name: Model name
            version: Specific version, or "latest" for newest

        Returns:
            Tuple of (model, metadata)
        """
        if version is None or version == "latest":
            versions = self.list_models(name)
            if not versions:
                raise ValueError(f"No versions found for model {name}")
            version = versions[-1]

        # Try MLflow first
        try:
            model_uri = f"models:/{name}/{version}"
            model = mlflow.sklearn.load_model(model_uri)

            # Load metadata
            meta_path = self.registry_dir / name / version / "metadata.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    metadata = ModelMetadata.from_dict(json.load(f))
            else:
                metadata = ModelMetadata(
                    name=name, version=version, model_type="sklearn",
                    task="unknown", target="unknown", features=[],
                    params={}, metrics={}, data_hash="", data_shape=(0, 0),
                    trained_at=datetime.utcnow().isoformat() + "Z"
                )

            return model, metadata
        except Exception as e:
            logger.warning(f"MLflow load failed, trying local: {e}")

        # Local fallback
        model_path = self.registry_dir / name / version / "model.pkl"
        meta_path = self.registry_dir / name / version / "metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Model {name} v{version} not found locally")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        with open(meta_path) as f:
            metadata = ModelMetadata.from_dict(json.load(f))

        return model, metadata

    def list_models(self, name: str | None = None) -> list[str]:
        """List available model versions."""
        if name:
            model_dir = self.registry_dir / name
            if not model_dir.exists():
                return []
            versions = [d.name for d in model_dir.iterdir() if d.is_dir() and (d / "metadata.json").exists()]
            return sorted(versions, key=lambda v: tuple(map(int, v.split("."))) if all(c.isdigit() or c == "." for c in v) else v)
        else:
            # List all model names
            if not self.registry_dir.exists():
                return []
            return [d.name for d in self.registry_dir.iterdir() if d.is_dir()]

    def get_metadata(self, name: str, version: str | None = None) -> ModelMetadata:
        """Get metadata without loading model."""
        if version is None or version == "latest":
            versions = self.list_models(name)
            if not versions:
                raise ValueError(f"No versions found for model {name}")
            version = versions[-1]

        meta_path = self.registry_dir / name / version / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata for {name} v{version} not found")

        with open(meta_path) as f:
            return ModelMetadata.from_dict(json.load(f))

    def compare_versions(self, name: str, versions: list[str]) -> pd.DataFrame:
        """Compare metrics across model versions."""
        rows = []
        for v in versions:
            meta = self.get_metadata(name, v)
            row = {"version": v, **meta.metrics, **{f"param_{k}": v for k, v in meta.params.items()}}
            rows.append(row)
        return pd.DataFrame(rows)

    def promote(self, name: str, version: str, stage: str = "Production") -> None:
        """Promote model version to stage (MLflow only)."""
        try:
            client = mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(name, version, stage)
            logger.info(f"Promoted {name} v{version} to {stage}")
        except Exception as e:
            logger.warning(f"Promotion failed: {e}")


# Global registry instance
_registry: ModelRegistry | None = None


def get_registry() -> ModelRegistry:
    """Get global registry instance."""
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry