"""Evaluation utilities for tennis racket swingweight prediction models."""

from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional, Sequence
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import RegressorMixin, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.utils.validation import check_is_fitted


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics for predictions.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Dictionary containing various regression metrics
    """
    mae = metrics.mean_absolute_error(y_true, y_pred)
    mse = metrics.mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    med_ae = metrics.median_absolute_error(y_true, y_pred)

    # R² score
    r2 = metrics.r2_score(y_true, y_pred)

    # Mean Absolute Percentage Error (if no zeros in y_true)
    mape = None
    if np.all(y_true != 0):
        mape = metrics.mean_absolute_percentage_error(y_true, y_pred)

    # Max error
    max_error = metrics.max_error(y_true, y_pred)

    # Explained variance score
    explained_var = metrics.explained_variance_score(y_true, y_pred)

    # Mean Squared Log Error (if all values are non-negative)
    msle = None
    if np.all(y_true >= 0) and np.all(y_pred >= 0):
        msle = metrics.mean_squared_log_error(y_true, y_pred)

    # Residual statistics
    residuals = y_true - y_pred
    residual_mean = np.mean(residuals)
    residual_std = np.std(residuals)
    residual_median = np.median(residuals)
    residual_mad = calculate_mad(residuals)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "median_ae": med_ae,
        "r2": r2,
        "mape": mape,
        "max_error": max_error,
        "explained_variance": explained_var,
        "msle": msle,
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "residual_median": residual_median,
        "residual_mad": residual_mad,
    }


def calculate_mad(x: np.ndarray) -> float:
    """
    Calculate Median Absolute Deviation (MAD) from median.

    Args:
        x: Input array

    Returns:
        Median absolute deviation
    """
    return np.median(np.absolute(x - np.median(x)))


def plot_diagnostics(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    figsize: Tuple[int, int] = (16, 12),
) -> None:
    """
    Create comprehensive diagnostic plots for regression analysis.

    Args:
        y_train: True training target values
        y_train_pred: Predicted training target values
        y_test: True test target values
        y_test_pred: Predicted test target values
        figsize: Figure size
    """
    train_residuals = y_train - y_train_pred
    test_residuals = y_test - y_test_pred

    fig, axes = plt.subplots(2, 3, figsize=figsize)

    # 1. Residual Distribution - Train
    axes[0, 0].hist(
        train_residuals, bins=50, edgecolor="black", alpha=0.7, color="blue"
    )
    axes[0, 0].axvline(0, color="red", linestyle="--", linewidth=2)
    axes[0, 0].axvline(
        np.median(train_residuals),
        color="orange",
        linestyle="--",
        linewidth=2,
        label="Median",
    )
    axes[0, 0].set_xlabel("Residuals")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].set_title("Train Set: Residual Distribution")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Residual Distribution - Test
    axes[0, 1].hist(
        test_residuals, bins=50, edgecolor="black", alpha=0.7, color="green"
    )
    axes[0, 1].axvline(0, color="red", linestyle="--", linewidth=2)
    axes[0, 1].axvline(
        np.median(test_residuals),
        color="orange",
        linestyle="--",
        linewidth=2,
        label="Median",
    )
    axes[0, 1].set_xlabel("Residuals")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].set_title("Test Set: Residual Distribution")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Q-Q Plot - Test (to check normality of residuals)
    from scipy import stats

    stats.probplot(test_residuals, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title("Test Set: Q-Q Plot")
    axes[0, 2].grid(True, alpha=0.3)

    # 4. Predicted vs Actual - Train
    axes[1, 0].scatter(y_train, y_train_pred, alpha=0.5, s=20, color="blue")
    min_val = min(y_train.min(), y_train_pred.min())
    max_val = max(y_train.max(), y_train_pred.max())
    axes[1, 0].plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )
    axes[1, 0].set_xlabel("True Values")
    axes[1, 0].set_ylabel("Predicted Values")
    axes[1, 0].set_title("Train Set: Predicted vs Actual")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 5. Predicted vs Actual - Test
    axes[1, 1].scatter(y_test, y_test_pred, alpha=0.5, s=20, color="green")
    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    axes[1, 1].plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect Prediction",
    )
    axes[1, 1].set_xlabel("True Values")
    axes[1, 1].set_ylabel("Predicted Values")
    axes[1, 1].set_title("Test Set: Predicted vs Actual")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 6. Residuals vs Predicted - Test (to check homoscedasticity)
    axes[1, 2].scatter(y_test_pred, test_residuals, alpha=0.5, s=20, color="green")
    axes[1, 2].axhline(0, color="red", linestyle="--", linewidth=2)
    axes[1, 2].set_xlabel("Predicted Values")
    axes[1, 2].set_ylabel("Residuals")
    axes[1, 2].set_title("Test Set: Residuals vs Predicted")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def evaluate_model(
    model: RegressorMixin,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    plot_diagnostics_flag: bool = True,
) -> Tuple[RegressorMixin, Dict[str, Any]]:
    """
    Evaluate a regression model on train and test sets.

    Args:
        model: Sklearn regressor to evaluate
        X_train: Training features
        y_train: Training targets
        X_test: Test features
        y_test: Test targets
        plot_diagnostics_flag: Whether to plot diagnostic charts

    Returns:
        Tuple of (fitted_model, metrics_dict)
    """
    # Fit the model
    model = model.fit(X_train, y_train)

    # Get predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics for both sets
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    # Calculate outliers for test set (3 MAD rule)
    test_residuals = y_test - y_test_pred
    test_residual_median = test_metrics["residual_median"]
    test_residual_mad = test_metrics["residual_mad"]
    lower_outliers = test_residuals < test_residual_median - 3 * test_residual_mad
    upper_outliers = test_residuals > test_residual_median + 3 * test_residual_mad
    n_outliers = np.sum(lower_outliers | upper_outliers)
    outlier_percentage = 100 * n_outliers / len(test_residuals)

    # Plot diagnostics if requested
    if plot_diagnostics_flag:
        plot_diagnostics(y_train, y_train_pred, y_test, y_test_pred)

    # Compile all metrics
    results = {
        "train": train_metrics,
        "test": test_metrics,
        "test_n_outliers": n_outliers,
        "test_outlier_percentage": outlier_percentage,
    }

    return model, results


def print_evaluation_results(results: Dict[str, Any]) -> None:
    """
    Pretty print evaluation results.

    Args:
        results: Dictionary of evaluation metrics from evaluate_model
    """
    print("=" * 70)
    print("MODEL EVALUATION RESULTS")
    print("=" * 70)

    # Train metrics
    train = results["train"]
    print("\nTRAIN SET METRICS:")
    print(f"  R²:                 {train['r2']:.4f}")
    print(f"  MAE:                {train['mae']:.4f}")
    print(f"  RMSE:               {train['rmse']:.4f}")
    print(f"  Median AE:          {train['median_ae']:.4f}")
    print(f"  Max Error:          {train['max_error']:.4f}")
    print(f"  Explained Variance: {train['explained_variance']:.4f}")
    if train["mape"] is not None:
        print(f"  MAPE:               {train['mape']:.4f}")
    if train["msle"] is not None:
        print(f"  MSLE:               {train['msle']:.4f}")

    print("\n  Residual Statistics:")
    print(f"    Mean:             {train['residual_mean']:.4f}")
    print(f"    Std Dev:          {train['residual_std']:.4f}")
    print(f"    Median:           {train['residual_median']:.4f}")
    print(f"    MAD:              {train['residual_mad']:.4f}")

    # Test metrics
    test = results["test"]
    print("\nTEST SET METRICS:")
    print(f"  R²:                 {test['r2']:.4f}")
    print(f"  MAE:                {test['mae']:.4f}")
    print(f"  RMSE:               {test['rmse']:.4f}")
    print(f"  Median AE:          {test['median_ae']:.4f}")
    print(f"  Max Error:          {test['max_error']:.4f}")
    print(f"  Explained Variance: {test['explained_variance']:.4f}")
    if test["mape"] is not None:
        print(f"  MAPE:               {test['mape']:.4f}")
    if test["msle"] is not None:
        print(f"  MSLE:               {test['msle']:.4f}")

    print("\n  Residual Statistics:")
    print(f"    Mean:             {test['residual_mean']:.4f}")
    print(f"    Std Dev:          {test['residual_std']:.4f}")
    print(f"    Median:           {test['residual_median']:.4f}")
    print(f"    MAD:              {test['residual_mad']:.4f}")

    print("\n  Outlier Analysis (3 MAD rule):")
    print(f"    N Outliers:       {results['test_n_outliers']}")
    print(f"    Outlier %:        {results['test_outlier_percentage']:.2f}%")

    print("=" * 70)


def evaluate_multiple_models(
    models: List[RegressorMixin],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    plot_diagnostics_flag: bool = False,
    feature_scaler: Optional[TransformerMixin] = None,
    target_scaler: Optional[TransformerMixin] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate multiple regression models and return comparison dataframes.

    Args:
        models: List of sklearn regressors to evaluate
        X_train: Training features
        y_train: Training targets
        X_test: Test features
        y_test: Test targets
        plot_diagnostics_flag: Whether to plot diagnostic charts
        feature_scaler: Optional scaler for features (e.g., StandardScaler())
        target_scaler: Optional scaler for target (e.g., StandardScaler())

    Returns:
        Tuple of (results_all, results_test) DataFrames
        - results_all: DataFrame with train and test metrics for all models
        - results_test: DataFrame with only test metrics, sorted by MAE
    """
    all_metrics = {}
    all_metrics_test = {}

    # Apply target scaling if specified
    if target_scaler is not None:
        y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).ravel()
    else:
        y_train_scaled = y_train
        y_test_scaled = y_test

    for model in models:
        # Wrap model with feature scaler if specified
        if feature_scaler is not None:
            model_to_evaluate = make_pipeline(feature_scaler, model)
        else:
            model_to_evaluate = model

        # Evaluate the model
        trained_model, metrics = evaluate_model(
            model_to_evaluate,
            X_train,
            y_train_scaled,
            X_test,
            y_test_scaled,
            plot_diagnostics_flag=plot_diagnostics_flag,
        )

        # Extract model name from string representation
        model_identifier = str(model).split("(")[0]

        # Store metrics
        all_metrics[f"{model_identifier}_train"] = metrics["train"]
        all_metrics[f"{model_identifier}_test"] = metrics["test"]
        all_metrics_test[f"{model_identifier}_test"] = metrics["test"]

    # Convert to DataFrames
    results_all = pd.DataFrame(all_metrics).T
    results_test = pd.DataFrame(all_metrics_test).T

    # Sort test results by MAE
    results_test = results_test.sort_values("mae")

    return results_all, results_test


# ==============================================================================
# OUT-OF-FOLD CROSS-VALIDATION (consolidated, model-agnostic, leakage-safe)
# ==============================================================================

# Map calculate_metrics keys to the column labels used in the OOF leaderboard.
_METRIC_LABELS = {
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R2",
    "bias": "bias",
    "median_ae": "MedianAE",
    "max_error": "MaxError",
}


@dataclass
class OOFResults:
    """Results from a leakage-safe out-of-fold cross-validation run.

    Attributes:
        leaderboard: Per-model fold mean/std for each requested metric, sorted by
            the ranking metric's mean (lowest first). Includes a ``Group`` column
            when ``model_groups`` was supplied.
        fold_metrics: One row per (model, fold) with the per-fold metric values.
        oof_predictions: Model name → out-of-fold prediction array (length == len(y)).
        prediction_counts: Model name → per-sample count of OOF predictions (all 1).
        best_model_name: Model with the lowest ranking-metric mean.
        model_groups: Optional model name → group label, carried for reporting.
    """

    leaderboard: pd.DataFrame
    fold_metrics: pd.DataFrame
    oof_predictions: Dict[str, np.ndarray]
    prediction_counts: Dict[str, np.ndarray]
    best_model_name: str
    model_groups: Optional[Dict[str, str]] = None


def _assert_preprocessors_unfitted(estimator: Any) -> None:
    """Assert that every preprocessing template nested in an estimator is unfitted.

    Recurses through pipelines, meta-estimators (``estimators``) and search
    wrappers (``estimator``) so no preprocessing step has seen data before the
    outer cross-validation splits it.
    """
    if isinstance(estimator, Pipeline):
        preprocessor = estimator.named_steps.get("preprocessor")
        if preprocessor is not None:
            try:
                check_is_fitted(preprocessor)
            except NotFittedError:
                pass
            else:
                raise AssertionError("Preprocessing must be unfitted before outer CV.")
    for _, child in getattr(estimator, "estimators", []):
        _assert_preprocessors_unfitted(child)
    nested = getattr(estimator, "estimator", None)
    if nested is not None:
        _assert_preprocessors_unfitted(nested)


def cross_validate_oof(
    models: Dict[str, Any],
    X: pd.DataFrame,
    y: Sequence[float],
    *,
    cv: int = 5,
    stratify: Optional[Sequence[Any]] = None,
    random_state: int = 42,
    model_groups: Optional[Dict[str, str]] = None,
    metric_keys: Sequence[str] = ("mae", "rmse", "r2", "bias"),
    verbose: bool = True,
) -> OOFResults:
    """Compare estimators with leakage-safe out-of-fold (OOF) cross-validation.

    Each estimator is cloned and fitted inside every fold, so any preprocessing or
    in-fold hyperparameter search (an estimator wrapped in ``RandomizedSearchCV``)
    only ever sees that fold's training data. This single engine subsumes plain
    k-fold model comparison and stratified nested CV.

    Args:
        models: Mapping of model name to an *unfitted* estimator. Estimators are
            typically ``Pipeline(preprocessor, model)`` so preprocessing is refit
            per fold; a ``RandomizedSearchCV``/``GridSearchCV`` enables nested,
            in-fold tuning.
        X: Raw feature DataFrame (preprocessing applied inside each fold).
        y: Target values.
        cv: Number of outer folds.
        stratify: Optional labels (e.g. manufacturer) for ``StratifiedKFold``.
            When ``None``, plain ``KFold`` is used.
        random_state: Seed for the fold splitter.
        model_groups: Optional model name → group label (e.g. ``"base"`` /
            ``"ensemble"``) carried into the results for reporting and group-wise
            refitting.
        metric_keys: Which ``calculate_metrics`` keys to aggregate. The first key
            (default ``"mae"``) determines ranking and best-model selection.
        verbose: Print per-fold progress.

    Returns:
        OOFResults with the leaderboard, per-fold metrics, OOF predictions, and the
        best model name.

    Examples:
        >>> results = cross_validate_oof(models, X_train, y_train, stratify=mfg)
        >>> name, fitted = refit_best(models, results, X_train, y_train)
    """
    if cv < 2:
        raise ValueError("cv must use at least two folds.")
    if not models:
        raise ValueError("At least one model is required.")
    if not metric_keys:
        raise ValueError("metric_keys must list at least one metric.")

    for estimator in models.values():
        _assert_preprocessors_unfitted(estimator)

    X_reset = X.reset_index(drop=True)
    y_array = np.asarray(y, dtype=float)
    if len(X_reset) != len(y_array):
        raise ValueError("X and y must have the same length.")

    if stratify is not None:
        strata = np.asarray(stratify)
        if len(strata) != len(y_array):
            raise ValueError("stratify must have the same length as y.")
        splitter: Any = StratifiedKFold(
            n_splits=cv, shuffle=True, random_state=random_state
        )
        split_iter = splitter.split(X_reset, strata)
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        split_iter = splitter.split(X_reset)

    oof_predictions = {
        name: np.full(len(y_array), np.nan, dtype=float) for name in models
    }
    prediction_counts = {name: np.zeros(len(y_array), dtype=int) for name in models}
    rows = []

    for fold, (train_idx, test_idx) in enumerate(split_iter, start=1):
        X_train, X_test = X_reset.iloc[train_idx], X_reset.iloc[test_idx]
        y_train, y_test = y_array[train_idx], y_array[test_idx]
        for name, estimator in models.items():
            fitted = clone(estimator).fit(X_train, y_train)
            predictions = np.asarray(fitted.predict(X_test), dtype=float)
            oof_predictions[name][test_idx] = predictions
            prediction_counts[name][test_idx] += 1
            fold_scores = calculate_metrics(y_test, predictions)
            fold_scores["bias"] = float(np.mean(predictions - y_test))
            row: Dict[str, Any] = {"Model": name, "Fold": fold}
            for key in metric_keys:
                row[_METRIC_LABELS.get(key, key)] = fold_scores[key]
            rows.append(row)
        if verbose:
            print(f"Completed outer fold {fold}/{cv}")

    for name in models:
        if not np.all(prediction_counts[name] == 1):
            raise AssertionError(
                f"Every sample must receive exactly one OOF prediction for {name}."
            )
        if not np.isfinite(oof_predictions[name]).all():
            raise AssertionError(
                f"OOF predictions for {name} contain missing or infinite values."
            )

    fold_metrics = pd.DataFrame(rows)
    metric_cols = [_METRIC_LABELS.get(key, key) for key in metric_keys]
    leaderboard = fold_metrics.groupby("Model", sort=False)[metric_cols].agg(
        ["mean", "std"]
    )
    leaderboard.columns = [
        f"{metric} {stat.title()}" for metric, stat in leaderboard.columns
    ]
    rank_col = f"{metric_cols[0]} Mean"
    leaderboard = leaderboard.sort_values(rank_col).reset_index()

    if model_groups is not None:
        leaderboard["Group"] = leaderboard["Model"].map(model_groups)

    best_model_name = str(leaderboard.iloc[0]["Model"])

    return OOFResults(
        leaderboard=leaderboard,
        fold_metrics=fold_metrics,
        oof_predictions=oof_predictions,
        prediction_counts=prediction_counts,
        best_model_name=best_model_name,
        model_groups=model_groups,
    )


def refit_best(
    models: Dict[str, Any],
    results: OOFResults,
    X: pd.DataFrame,
    y: Sequence[float],
    group: Optional[str] = None,
) -> Tuple[str, Any]:
    """Clone and refit the best OOF model on all supplied data.

    Args:
        models: The same model mapping passed to ``cross_validate_oof``.
        results: OOF results whose leaderboard determines the winner.
        X: Feature DataFrame to refit on.
        y: Target values.
        group: When given, restrict the choice to models in this ``model_groups``
            group (e.g. ``"base"`` or ``"ensemble"``).

    Returns:
        Tuple of (best_model_name, fitted_estimator).
    """
    leaderboard = results.leaderboard
    if group is not None:
        if results.model_groups is None:
            raise ValueError("model_groups was not provided to cross_validate_oof.")
        in_group = [name for name, g in results.model_groups.items() if g == group]
        candidates = leaderboard[leaderboard["Model"].isin(in_group)]
        if candidates.empty:
            raise ValueError(f"No models found in group {group!r}.")
        best_name = str(candidates.iloc[0]["Model"])
    else:
        best_name = results.best_model_name

    fitted = clone(models[best_name]).fit(
        X.reset_index(drop=True), np.asarray(y, dtype=float)
    )
    return best_name, fitted
