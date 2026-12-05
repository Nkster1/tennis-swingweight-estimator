"""Thin MLflow reporting layer for swingweight prediction experiments.

This module is the only place that imports MLflow. It is shaped around the
objects the evaluation code already returns (``OOFResults``) so that experiment
notebooks can log OOF and test metrics with one-line calls while the modelling
code stays tracking-free.
"""

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import pandas as pd

from .evaluation import OOFResults


def setup_tracking(experiment_name: str, tracking_uri: str = "mlruns") -> None:
    """Point MLflow at a local file store and select the active experiment.

    Args:
        experiment_name: Name of the MLflow experiment to log runs under.
        tracking_uri: Directory for the local file-based tracking store.
    """
    # MLflow 3.x puts the local file store in maintenance mode; opt back in so the
    # lightweight `mlruns/` directory store keeps working for this research setup.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    store = Path(tracking_uri).resolve()
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(store.as_uri())
    mlflow.set_experiment(experiment_name)


def _git_commit() -> Optional[str]:
    """Return the short git commit hash, or None when unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _sanitize_key(key: str) -> str:
    """Make a leaderboard column name safe to use as an MLflow metric key."""
    return key.replace(" ", "_")


def log_oof_results(
    results: OOFResults,
    run_name: str,
    *,
    best_model: Any = None,
    params: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, Any]] = None,
) -> str:
    """Log an OOF cross-validation comparison as one parent run with child runs.

    The parent run holds the leaderboard artifact, run-level params/tags, the
    git commit, and (optionally) the fitted best-model pipeline. Each leaderboard
    row becomes a nested child run carrying that model's numeric metrics.

    Args:
        results: Output of ``cross_validate_oof``.
        run_name: Name for the parent run.
        best_model: Optional fitted estimator to log as a ``model`` artifact on
            the parent run.
        params: Optional run-level params to record on the parent.
        tags: Optional run-level tags to record on the parent.

    Returns:
        The parent run id, so test metrics can later be attached to the same run.
    """
    leaderboard = results.leaderboard
    metric_cols = [
        col
        for col in leaderboard.columns
        if col not in ("Model", "Group")
        and pd.api.types.is_numeric_dtype(leaderboard[col])
        and not pd.api.types.is_bool_dtype(leaderboard[col])
    ]

    commit = _git_commit()
    with mlflow.start_run(run_name=run_name) as parent:
        parent_id = parent.info.run_id
        if commit is not None:
            mlflow.set_tag("git_commit", commit)
        mlflow.set_tag("best_model", results.best_model_name)
        if tags:
            mlflow.set_tags(tags)
        if params:
            mlflow.log_params(params)

        mlflow.log_table(data=leaderboard, artifact_file="leaderboard.json")

        for _, row in leaderboard.iterrows():
            model_name = str(row["Model"])
            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_param("Model", model_name)
                if results.model_groups is not None:
                    group = results.model_groups.get(model_name)
                    if group is not None:
                        mlflow.set_tag("group", group)
                mlflow.log_metrics(
                    {_sanitize_key(col): float(row[col]) for col in metric_cols}
                )

        if best_model is not None:
            # cloudpickle handles arbitrary sklearn estimators (GP kernels, full
            # pipelines, ensembles); MLflow 3.x's default "skops" format rejects
            # any type outside its trust allowlist.
            mlflow.sklearn.log_model(
                best_model, name="model", serialization_format="cloudpickle"
            )

    return parent_id


def log_test_metrics(run_id: str, metrics: Dict[str, float]) -> None:
    """Attach hold-out test metrics to an existing run.

    Reopens ``run_id`` so train/CV and test numbers live on the same run.

    Args:
        run_id: Id of the run to extend (typically from ``log_oof_results``).
        metrics: Metric name → value to log.
    """
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
