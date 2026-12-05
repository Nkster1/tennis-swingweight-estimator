"""Utility functions for supervised learning experiments on racket swingweight prediction.

This module contains reusable functions extracted from the supervised learning
notebook to eliminate code duplication and improve maintainability.
"""

from typing import Tuple, Dict, Any, Optional, List, Sequence
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, DotProduct
from sklearn.model_selection import (
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_pinball_loss,
    make_scorer,
)
from sklearn.inspection import permutation_importance
from scipy.stats import uniform, randint, gaussian_kde


# ==============================================================================
# DATA PREPARATION
# ==============================================================================

def prepare_train_val_test_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'swingweight',
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create consistent train/val/test splits from a DataFrame.

    This function ensures consistent data splitting across all experiments
    by using the same random seed and split proportions.

    Args:
        df: Source DataFrame containing features and target
        feature_cols: List of feature column names to include
        target_col: Name of the target column. Default: 'swingweight'
        test_size: Proportion for test set. Default: 0.15
        val_size: Proportion for validation set. Default: 0.15
        random_state: Random seed for reproducibility. Default: 42

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)

    Examples:
        >>> X_tr, X_v, X_te, y_tr, y_v, y_te = prepare_train_val_test_split(
        ...     df, ['weight', 'balance', 'length', 'headsize', 'mfg']
        ... )
    """
    # Select features and target
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    # Second split: separate validation from training
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, shuffle=True
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


# ==============================================================================
# FEATURE ENGINEERING
# ==============================================================================


def engineer_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer physics-based features for swingweight prediction.

    Creates features based on physical principles of moment of inertia:
    - balance_cm: Cleaned balance point in centimeters
    - dist_pivot: Distance from 10cm pivot point
    - phys_moi: Point mass term M*(b-10)^2
    - phys_torque: Torque term M*b
    - phys_beam: Beam inertia term M*L^2
    - log_weight: Log-transformed weight
    - log_dist: Log-transformed distance from pivot
    - log_phys_moi: Log-transformed MOI
    - log_phys_torque: Log-transformed torque

    Args:
        df: DataFrame with columns ['weight', 'balance', 'length']

    Returns:
        DataFrame with original columns plus engineered features

    Notes:
        - Modifies a copy of the input DataFrame
        - Requires positive weight and length values
        - Balance must be > 10cm for log_dist to work
    """
    df = df.copy()

    # --- A. Robust Unit Cleaning ---
    df['balance_cm'] = df['balance']

    # --- B. Physics Feature Generation ---
    # distance from pivot (10cm)
    df['dist_pivot'] = df['balance_cm'] - 10

    # 1. The Point Mass Term (M * d^2)
    df['phys_moi'] = df['weight'] * (df['dist_pivot']**2)

    # 2. Torque (M * d)
    df['phys_torque'] = df['weight'] * df['balance_cm']

    # 3. Beam Inertia (M * L^2)
    df['phys_beam'] = df['weight'] * (df['length']**2)

    # --- C. Log Transformations ---
    # We log-transform the Target and the Multiplicative Features
    # This linearizes the relationship for the regression model
    df['log_weight'] = np.log(df['weight'])
    df['log_dist'] = np.log(df['dist_pivot'])

    # We also log the combined physical terms to handle scale
    df['log_phys_moi'] = np.log(df['phys_moi'])
    df['log_phys_torque'] = np.log(df['phys_torque'])

    return df


def engineer_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add manufacturer × balance and manufacturer × weight interaction terms.

    Creates one column per (brand, feature) pair by multiplying a binary
    brand indicator against each continuous feature. This allows the model
    to learn brand-specific balance and weight slopes rather than a single
    global coefficient.

    Args:
        df: DataFrame with columns ['mfg', 'balance', 'weight']

    Returns:
        DataFrame with added columns named ``mfg_{brand}_x_balance`` and
        ``mfg_{brand}_x_weight`` for every unique brand in ``df['mfg']``.

    Examples:
        >>> df_feat = engineer_interaction_features(df)
        >>> interaction_cols = [c for c in df_feat.columns if '_x_balance' in c or '_x_weight' in c]
    """
    df = df.copy()
    mfg_dummies = pd.get_dummies(df['mfg'], prefix='mfg', dtype=float)
    for brand_col in mfg_dummies.columns:
        df[f'{brand_col}_x_balance'] = mfg_dummies[brand_col] * df['balance']
        df[f'{brand_col}_x_weight'] = mfg_dummies[brand_col] * df['weight']
    return df


# ==============================================================================
# PREPROCESSING
# ==============================================================================

def create_standard_preprocessor(
    numerical_cols: List[str] = None,
    categorical_cols: List[str] = None
) -> ColumnTransformer:
    """Create standard preprocessor with StandardScaler and OneHotEncoder.

    This matches the preprocessing pattern used in the supervised learning notebook.
    Uses StandardScaler for numerical features and OneHotEncoder with
    handle_unknown='ignore' for categorical features.

    Args:
        numerical_cols: List of numerical column names.
            Default: ['headsize', 'length', 'weight', 'balance']
        categorical_cols: List of categorical column names.
            Default: ['mfg']

    Returns:
        Unfitted ColumnTransformer ready for fit_transform()

    Pattern:
        - Numerical: StandardScaler()
        - Categorical: OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    Examples:
        >>> preprocessor = create_standard_preprocessor()
        >>> X_train_transformed = preprocessor.fit_transform(X_train)
        >>> X_val_transformed = preprocessor.transform(X_val)
    """
    if numerical_cols is None:
        numerical_cols = ['headsize', 'length', 'weight', 'balance']
    if categorical_cols is None:
        categorical_cols = ['mfg']

    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    return preprocessor


def create_hybrid_preprocessor(
    numerical_cols: List[str] = None,
    categorical_cols: List[str] = None
) -> ColumnTransformer:
    """Create hybrid preprocessor with physics features.

    Identical to create_standard_preprocessor but with default columns
    including physics-engineered features.

    Args:
        numerical_cols: List of numerical column names (includes physics features).
            Default: ['weight', 'balance_cm', 'headsize', 'length',
                      'phys_moi', 'phys_torque', 'phys_beam']
        categorical_cols: List of categorical column names.
            Default: ['mfg']

    Returns:
        Unfitted ColumnTransformer ready for fit_transform()
    """
    if numerical_cols is None:
        numerical_cols = [
            'weight', 'balance_cm', 'headsize', 'length',
            'phys_moi', 'phys_torque', 'phys_beam'
        ]
    if categorical_cols is None:
        categorical_cols = ['mfg']

    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    return preprocessor


# ==============================================================================
# REGRESSION ENSEMBLES
# ==============================================================================

def _pipeline(preprocessor: ColumnTransformer, model: Any) -> Pipeline:
    """Build an unfitted preprocessing/model pipeline from templates."""
    return Pipeline([
        ('preprocessor', clone(preprocessor)),
        ('model', clone(model)),
    ])


def create_regression_ensemble_templates(
    preprocessor: ColumnTransformer,
    stacking_cv: int = 3,
    xgb_search_cv: int = 3,
    xgb_n_iter: int = 30,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Create leakage-safe base-regressor and ensemble templates.

    Every base estimator owns a separate clone of the preprocessor. XGBoost
    tuning is also part of its estimator template, so its randomized search is
    fitted only from the training portion of each outer fold.

    Args:
        preprocessor: Unfitted feature preprocessor.
        stacking_cv: Inner folds used to create stacking meta-features.
        xgb_search_cv: Inner folds used by the XGBoost parameter search.
        xgb_n_iter: Number of XGBoost parameter candidates.
        random_state: Random seed for reproducibility.
        n_jobs: Parallel jobs used by the XGBoost search.

    Returns:
        ``(base_models, ensembles)`` dictionaries of unfitted estimators.
    """
    if stacking_cv < 2 or xgb_search_cv < 2:
        raise ValueError("Inner cross-validation must use at least two folds.")
    if xgb_n_iter < 1:
        raise ValueError("xgb_n_iter must be positive.")

    kernel = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    xgb_pipeline = _pipeline(
        preprocessor,
        XGBRegressor(
            max_depth=2,
            objective='reg:absoluteerror',
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        ),
    )
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipeline,
        param_distributions={
            'model__n_estimators': randint(100, 600),
            'model__learning_rate': uniform(0.01, 0.15),
            'model__subsample': uniform(0.5, 0.5),
            'model__colsample_bytree': uniform(0.4, 0.6),
            'model__min_child_weight': randint(5, 25),
        },
        n_iter=xgb_n_iter,
        scoring='neg_mean_absolute_error',
        cv=xgb_search_cv,
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
    )

    base_models = {
        'Lasso CV': _pipeline(
            preprocessor,
            LassoCV(cv=3, max_iter=5000, random_state=random_state),
        ),
        'Gaussian Process (RBF)': _pipeline(
            preprocessor,
            GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=2,
                random_state=random_state,
            ),
        ),
        'Gradient Boosting': _pipeline(
            preprocessor,
            GradientBoostingRegressor(
                n_estimators=200,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=10,
                loss='absolute_error',
                random_state=random_state,
            ),
        ),
        'XGBoost (tuned)': xgb_search,
    }
    named_estimators = [
        (f'model_{index}', clone(estimator))
        for index, estimator in enumerate(base_models.values())
    ]
    ensembles = {
        'Voting (equal weights)': VotingRegressor(
            estimators=named_estimators,
            weights=None,
            n_jobs=1,
        ),
        'Stacking (RidgeCV)': StackingRegressor(
            estimators=named_estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 13)),
            cv=stacking_cv,
            passthrough=False,
            n_jobs=1,
        ),
    }
    return base_models, ensembles


def summarize_regression_predictions(
    y: Sequence[float],
    predictions: Dict[str, Sequence[float]],
) -> pd.DataFrame:
    """Summarize MAE, RMSE, and R-squared for multiple prediction arrays."""
    y_array = np.asarray(y, dtype=float)
    rows = []
    for name, values in predictions.items():
        predicted = np.asarray(values, dtype=float)
        if predicted.shape != y_array.shape:
            raise ValueError(f"Predictions for {name} do not match y.")
        rows.append({
            'Model': name,
            'MAE': mean_absolute_error(y_array, predicted),
            'RMSE': np.sqrt(mean_squared_error(y_array, predicted)),
            'R2': r2_score(y_array, predicted),
        })
    return pd.DataFrame(rows).sort_values('MAE').reset_index(drop=True)


def plot_ensemble_oof_diagnostics(
    y: Sequence[float],
    oof_predictions: Dict[str, np.ndarray],
    model_names: Optional[Sequence[str]] = None,
    figsize: Tuple[int, int] = (14, 5),
    prediction_label: str = 'OOF predicted',
    title: str = 'Outer-CV out-of-fold diagnostics',
) -> None:
    """Plot actual-versus-predicted and residuals for selected models."""
    y_array = np.asarray(y, dtype=float)
    names = list(model_names or oof_predictions.keys())
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    for name, color in zip(names, colors):
        predictions = np.asarray(oof_predictions[name])
        axes[0].scatter(y_array, predictions, label=name, alpha=0.55, color=color)
        axes[1].scatter(
            predictions, y_array - predictions, label=name, alpha=0.55, color=color
        )
    low = min(y_array.min(), *(oof_predictions[name].min() for name in names))
    high = max(y_array.max(), *(oof_predictions[name].max() for name in names))
    axes[0].plot([low, high], [low, high], 'k--', lw=1.5)
    axes[1].axhline(0, color='black', ls='--', lw=1.5)
    axes[0].set(xlabel='Actual', ylabel=prediction_label, title='Actual vs predicted')
    axes[1].set(xlabel=prediction_label, ylabel='Residual', title='Residuals')
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ==============================================================================
# MODEL TUNING
# ==============================================================================

def tune_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_distributions: Optional[Dict[str, Any]] = None,
    n_iter: int = 50,
    cv: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True
) -> Tuple[GradientBoostingRegressor, Dict[str, Any]]:
    """Tune GradientBoostingRegressor using RandomizedSearchCV.

    Args:
        X_train: Training features (already preprocessed)
        y_train: Training targets
        param_distributions: Custom parameter distributions. If None, uses default.
        n_iter: Number of parameter combinations to try
        cv: Number of cross-validation folds
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)
        verbose: Whether to print progress

    Returns:
        Tuple of (best_estimator, best_params_dict)

    Default Parameter Distributions (matching notebook exactly):
        - n_estimators: randint(100, 500)
        - max_depth: randint(2, 5)
        - learning_rate: uniform(0.01, 0.2)
        - subsample: uniform(0.6, 0.4)
        - min_samples_leaf: randint(1, 10)

    Examples:
        >>> best_gbm, params = tune_gradient_boosting(X_train, y_train)
        >>> print(f"Best params: {params}")
    """
    if param_distributions is None:
        param_distributions = {
            'n_estimators':     randint(100, 1000),
            'learning_rate':    uniform(0.01, 0.2),
            'subsample':        uniform(0.5, 0.5),
            'min_samples_leaf': randint(3, 20),
            'max_features':     uniform(0.3, 0.7),
        }

    gbm = GradientBoostingRegressor(random_state=random_state, max_depth=1)

    search = RandomizedSearchCV(
        gbm,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs
    )

    if verbose:
        print("Tuning Gradient Boosting... this may take a moment.")

    search.fit(X_train, y_train)

    if verbose:
        print(f"Best Params: {search.best_params_}")

    return search.best_estimator_, search.best_params_


def tune_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_distributions: Optional[Dict[str, Any]] = None,
    n_iter: int = 100,
    cv: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True,
) -> Tuple[XGBRegressor, Dict[str, Any]]:
    """Tune XGBRegressor with max_depth fixed at 1 (stumps) via RandomizedSearchCV.

    Args:
        X_train: Training features (already preprocessed)
        y_train: Training targets
        param_distributions: Custom parameter distributions. If None, uses default.
        n_iter: Number of parameter combinations to try
        cv: Number of cross-validation folds
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)
        verbose: Whether to print progress

    Returns:
        Tuple of (best_estimator, best_params_dict)
    """
    if param_distributions is None:
        param_distributions = {
            'max_depth': randint(1, 3),
            'n_estimators':     randint(100, 600),
            'learning_rate':    uniform(0.01, 0.15),
            'subsample':        uniform(0.5, 0.5),
            'colsample_bytree': uniform(0.4, 0.6),
            'min_child_weight': randint(5, 25),
        }

    xgb = XGBRegressor(
        objective='reg:absoluteerror',
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=random_state,
        verbosity=0,
    )

    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    if verbose:
        print("Tuning XGBoost... this may take a moment.")

    search.fit(X_train, y_train)

    if verbose:
        print(f"Best Params: {search.best_params_}")

    return search.best_estimator_, search.best_params_


def tune_xgboost_quantile(
    X_train: np.ndarray,
    y_train: np.ndarray,
    quantile: float,
    param_distributions: Optional[Dict[str, Any]] = None,
    n_iter: int = 100,
    cv: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True,
) -> Tuple[XGBRegressor, Dict[str, Any]]:
    """Tune an XGBoost quantile regressor via RandomizedSearchCV.

    Mirrors :func:`tune_xgboost` (same stump search space and CV machinery) but optimizes the
    pinball loss for a single quantile instead of MAE, so the result predicts a conditional
    quantile of the target. Fit two of these (e.g. ``quantile=0.10`` and ``quantile=0.90``)
    to obtain the lower/upper bounds of an 80% prediction interval.

    Args:
        X_train: Training features (already preprocessed).
        y_train: Training targets.
        quantile: Target quantile in (0, 1), e.g. 0.10 for P10 or 0.90 for P90.
        param_distributions: Custom parameter distributions. If None, uses the same default
            as :func:`tune_xgboost`.
        n_iter: Number of parameter combinations to try.
        cv: Number of cross-validation folds.
        random_state: Random seed for reproducibility.
        n_jobs: Number of parallel jobs (-1 uses all cores).
        verbose: Whether to print progress.

    Returns:
        Tuple of (best_estimator, best_params_dict).

    Raises:
        ValueError: If ``quantile`` is not strictly between 0 and 1.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    if param_distributions is None:
        param_distributions = {
            'max_depth': randint(1, 3),
            'n_estimators':     randint(100, 600),
            'learning_rate':    uniform(0.01, 0.15),
            'subsample':        uniform(0.5, 0.5),
            'colsample_bytree': uniform(0.4, 0.6),
            'min_child_weight': randint(5, 25),
        }

    xgb = XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=quantile,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=random_state,
        verbosity=0,
    )

    pinball_scorer = make_scorer(
        mean_pinball_loss, alpha=quantile, greater_is_better=False
    )

    search = RandomizedSearchCV(
        xgb,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=pinball_scorer,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    if verbose:
        print(f"Tuning XGBoost quantile regressor (q={quantile})... this may take a moment.")

    search.fit(X_train, y_train)

    if verbose:
        print(f"Best Params (q={quantile}): {search.best_params_}")

    return search.best_estimator_, search.best_params_


# ==============================================================================
# TRAINING
# ==============================================================================

def run_experiment(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    verbose: bool = True
) -> Tuple[Any, Dict[str, float]]:
    """Train model and evaluate on train/validation sets.

    Args:
        model: Sklearn-compatible model (unfitted)
        model_name: Display name for the model
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        verbose: Whether to print results

    Returns:
        Tuple of (fitted_model, metrics_dict)

    Metrics Dict Contains:
        - 'Model': model_name
        - 'Train MAE': training MAE rounded to 3 decimals
        - 'Val MAE': validation MAE rounded to 3 decimals
        - 'Gap': validation MAE - training MAE (overfitting indicator)

    Examples:
        >>> model, metrics = run_experiment(
        ...     LinearRegression(), "Linear OLS",
        ...     X_train, y_train, X_val, y_val
        ... )
        Finished: Linear OLS | Val MAE: 5.385
    """
    # 1. Train
    model.fit(X_train, y_train)

    # 2. Predict
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # 3. Calculate MAE
    mae_train = mean_absolute_error(y_train, train_pred)
    mae_val = mean_absolute_error(y_val, val_pred)

    # 4. Log Results
    # We calculate the "Generalization Gap" (Val - Train) to spot overfitting
    entry = {
        'Model': model_name,
        'Train MAE': round(mae_train, 3),
        'Val MAE': round(mae_val, 3),
        'Gap': round(mae_val - mae_train, 3)
    }

    if verbose:
        print(f"Finished: {model_name} | Val MAE: {mae_val:.3f}")

    return model, entry


# ==============================================================================
# EVALUATION
# ==============================================================================

def calculate_and_print_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dataset_name: str = "Test",
    baseline_mae: Optional[float] = None
) -> float:
    """Calculate MAE and print formatted result.

    Args:
        y_true: True target values
        y_pred: Predicted target values
        dataset_name: Name of dataset for display (e.g., "Test", "Validation")
        baseline_mae: Optional baseline MAE for comparison

    Returns:
        Mean Absolute Error value

    Examples:
        >>> mae = calculate_and_print_mae(y_test, y_pred, "Test", baseline_mae=5.4)
        --- FINAL TEST SET RESULTS ---
        Test MAE: 4.129 kg·cm²
        Improvement over Linear Baseline: 1.27 points
    """
    mae = mean_absolute_error(y_true, y_pred)

    print(f"--- FINAL {dataset_name.upper()} SET RESULTS ---")
    print(f"{dataset_name} MAE: {mae:.3f} kg·cm²")

    if baseline_mae is not None:
        improvement = baseline_mae - mae
        print(f"Improvement over Linear Baseline: {improvement:.2f} points")

    return mae


# ==============================================================================
# VISUALIZATION
# ==============================================================================

def plot_actual_vs_predicted(
    y_actual: np.ndarray,
    y_predicted: np.ndarray,
    title: str = "Actual vs Predicted",
    figsize: Tuple[int, int] = (8, 6),
    alpha: float = 0.7,
    color: str = 'blue',
    show_perfect_line: bool = True,
    manufacturer: Optional[np.ndarray] = None
) -> None:
    """Create scatter plot of actual vs predicted values.

    Args:
        y_actual: True target values
        y_predicted: Predicted target values
        title: Plot title
        figsize: Figure size as (width, height)
        alpha: Point transparency (0-1)
        color: Point color (if manufacturer not provided)
        show_perfect_line: Whether to show y=x perfect prediction line
        manufacturer: Optional array for color-coding by manufacturer

    Examples:
        >>> plot_actual_vs_predicted(y_test, y_pred, "Final Model")
        >>> plot_actual_vs_predicted(y_test, y_pred, manufacturer=X_test['mfg'])
    """
    plt.figure(figsize=figsize)

    if manufacturer is not None:
        sns.scatterplot(x=y_actual, y=y_predicted, hue=manufacturer,
                       s=100, alpha=alpha)
    else:
        plt.scatter(y_actual, y_predicted, alpha=alpha, color=color)

    if show_perfect_line:
        # Use actual data range for the perfect prediction line
        min_val = min(y_actual.min(), y_predicted.min())
        max_val = max(y_actual.max(), y_predicted.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2,
                 label='Perfect Prediction')

    plt.xlabel("Actual Swingweight")
    plt.ylabel("Predicted Swingweight")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_residuals(
    y_oof: np.ndarray,
    oof_preds: np.ndarray,
    y_test: np.ndarray,
    test_preds: np.ndarray,
    oof_label: str = "OOF (Train CV)",
    test_label: str = "Test",
    figsize: Tuple[int, int] = (14, 10),
) -> None:
    """Plot residual diagnostics for OOF and test predictions side by side.

    Shows residual histograms with KDE and residuals-vs-predicted scatter for
    both splits, with a summary statistics table printed below.

    Args:
        y_oof: True targets for the OOF split (full training set)
        oof_preds: Out-of-fold predicted values from cross-validation
        y_test: True targets for the held-out test set
        test_preds: Predicted values for the test set
        oof_label: Display label for the OOF column
        test_label: Display label for the test column
        figsize: Figure size as (width, height)

    Examples:
        >>> plot_residuals(y_train, oof_preds['Lasso CV'], y_test, y_pred_test)
    """
    y_oof = np.asarray(y_oof)
    oof_preds = np.asarray(oof_preds)
    y_test = np.asarray(y_test)
    test_preds = np.asarray(test_preds)

    res_oof = y_oof - oof_preds
    res_test = y_test - test_preds
    mae_oof = np.mean(np.abs(res_oof))
    mae_test = np.mean(np.abs(res_test))

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    palette = {'oof': 'steelblue', 'test': 'darkorange'}

    for ax, res, label, color, mae in [
        (axes[0, 0], res_oof,  oof_label,  palette['oof'],  mae_oof),
        (axes[0, 1], res_test, test_label, palette['test'], mae_test),
    ]:
        ax.hist(res, bins=20, alpha=0.55, color=color, edgecolor='white', density=True)
        kde_x = np.linspace(res.min() - 2, res.max() + 2, 300)
        ax.plot(kde_x, gaussian_kde(res)(kde_x), color=color, lw=2)
        ax.axvline(0, color='red', ls='--', lw=1.5, label='Zero')
        ax.axvline(res.mean(), color='k', ls=':', lw=1.5, label=f'Mean = {res.mean():.2f}')
        ax.set_title(f'{label}  (MAE = {mae:.2f})')
        ax.set_xlabel('Residual  (Actual − Predicted)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for ax, res, preds, label, color in [
        (axes[1, 0], res_oof,  oof_preds,  oof_label,  palette['oof']),
        (axes[1, 1], res_test, test_preds, test_label, palette['test']),
    ]:
        ax.scatter(preds, res, alpha=0.7, s=45, color=color, edgecolors='white', lw=0.5)
        ax.axhline(0, color='red', ls='--', lw=1.5)
        ax.set_title(f'{label}: Residuals vs Predicted')
        ax.set_xlabel('Predicted Swingweight')
        ax.set_ylabel('Residual  (Actual − Predicted)')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Residual Diagnostics', fontsize=13)
    plt.tight_layout()
    plt.show()

    header = f"{'':>20} {oof_label:>14} {test_label:>14}"
    print(f"\n{header}")
    print('─' * len(header))
    for label, vals in [
        ('MAE',           (mae_oof,                    mae_test)),
        ('Mean residual', (res_oof.mean(),              res_test.mean())),
        ('Std residual',  (res_oof.std(),               res_test.std())),
        ('Max |residual|',(np.max(np.abs(res_oof)),     np.max(np.abs(res_test)))),
    ]:
        print(f"{label:>20} {vals[0]:>14.3f} {vals[1]:>14.3f}")


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    X: np.ndarray,
    y: np.ndarray,
    top_n: int = 10,
    figsize: Tuple[int, int] = (10, 6),
    n_repeats: int = 10,
    random_state: int = 42,
) -> None:
    """Plot permutation feature importance with error bars.

    Args:
        model: Trained sklearn-compatible model
        feature_names: List of feature names corresponding to columns in X
        X: Feature matrix to evaluate on (prefer validation set to avoid overfitting bias)
        y: Target values corresponding to X
        top_n: Number of top features to display
        figsize: Figure size as (width, height)
        n_repeats: Number of permutation shuffles per feature
        random_state: Random seed for reproducibility

    Examples:
        >>> plot_feature_importance(best_gbm, feature_names, X_val, y_val, top_n=10)
    """
    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring='neg_mean_absolute_error',
    )

    df_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': result.importances_mean,
        'Std': result.importances_std,
    }).sort_values('Importance', ascending=False).head(top_n)

    plt.figure(figsize=figsize)
    plt.barh(
        df_imp['Feature'][::-1],
        df_imp['Importance'][::-1],
        xerr=df_imp['Std'][::-1],
        color='steelblue', alpha=0.8, capsize=3,
    )
    plt.title('Permutation Feature Importance')
    plt.xlabel('Mean decrease in MAE when feature is shuffled')
    plt.tight_layout()
    plt.show()

    print(df_imp[['Feature', 'Importance', 'Std']].to_string(index=False))


# ==============================================================================
# UNIFIED EVALUATION FUNCTIONS
# ==============================================================================

def evaluate_baseline_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    numerical_cols: List[str] = None,
    categorical_cols: List[str] = None,
    verbose: bool = True
) -> Tuple[pd.DataFrame, ColumnTransformer, Dict[str, Any]]:
    """Evaluate multiple baseline models on pre-split data.

    This function:
    1. Creates and fits a preprocessor on training data
    2. Runs all baseline models
    3. Returns a leaderboard sorted by validation MAE
    4. Optionally evaluates on test set

    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        X_test: Optional test features
        y_test: Optional test targets
        numerical_cols: List of numerical column names.
            If None, infers from X_train dtypes.
        categorical_cols: List of categorical column names.
            If None, infers from X_train dtypes.
        verbose: Whether to print progress. Default: True

    Returns:
        Tuple of (leaderboard_df, fitted_preprocessor, best_models_dict)

    Examples:
        >>> leaderboard, preprocessor, models = evaluate_baseline_models(
        ...     X_train, y_train, X_val, y_val, X_test, y_test
        ... )
    """
    # Infer column types if not provided
    if numerical_cols is None:
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    if categorical_cols is None:
        categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

    # Create and fit preprocessor
    preprocessor = create_standard_preprocessor(numerical_cols, categorical_cols)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    if X_test is not None:
        X_test_processed = preprocessor.transform(X_test)

    # Get standard model suite
    models = create_standard_model_suite()

    # Run comparison
    leaderboard = compare_multiple_models(
        models, X_train_processed, y_train, X_val_processed, y_val, verbose=verbose
    )

    # Store best models
    best_models = {}
    for model_name, model in models.items():
        # Models have already been fitted in compare_multiple_models
        best_models[model_name] = model

    # Optionally evaluate on test set
    if X_test is not None and y_test is not None:
        if verbose:
            print("\n--- Test Set Evaluation (Top 3 Models) ---")
        for idx, row in leaderboard.head(3).iterrows():
            model_name = row['Model']
            model = best_models[model_name]
            y_test_pred = model.predict(X_test_processed)
            mae_test = mean_absolute_error(y_test, y_test_pred)
            if verbose:
                print(f"{model_name}: Test MAE = {mae_test:.3f}")

    return leaderboard, preprocessor, best_models


def tune_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame = None,
    y_test: pd.Series = None,
    preprocessor: ColumnTransformer = None,
    numerical_cols: List[str] = None,
    categorical_cols: List[str] = None,
    model_type: str = 'gradient_boosting',
    n_iter: int = 50,
    cv: int = 5,
    random_state: int = 42,
    verbose: bool = True
) -> Tuple[Any, Dict[str, Any], float, Optional[float]]:
    """Tune hyperparameters for the best model on pre-split data.

    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        X_test: Optional test features
        y_test: Optional test targets
        preprocessor: Optional fitted preprocessor. If None, creates one.
        numerical_cols: List of numerical columns (if preprocessor is None)
        categorical_cols: List of categorical columns (if preprocessor is None)
        model_type: Type of model to tune. Default: 'gradient_boosting'
        n_iter: Number of hyperparameter combinations. Default: 50
        cv: Number of CV folds. Default: 5
        random_state: Random seed. Default: 42
        verbose: Whether to print progress. Default: True

    Returns:
        Tuple of (best_model, best_params, val_mae, test_mae)
        test_mae is None if test set not provided

    Examples:
        >>> model, params, val_mae, test_mae = tune_best_model(
        ...     X_train, y_train, X_val, y_val, X_test, y_test
        ... )
    """
    # Create preprocessor if not provided
    if preprocessor is None:
        if numerical_cols is None:
            numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if categorical_cols is None:
            categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

        preprocessor = create_standard_preprocessor(numerical_cols, categorical_cols)
        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)
        if X_test is not None:
            X_test_processed = preprocessor.transform(X_test)
    else:
        X_train_processed = preprocessor.transform(X_train)
        X_val_processed = preprocessor.transform(X_val)
        if X_test is not None:
            X_test_processed = preprocessor.transform(X_test)

    # Tune model
    if model_type == 'gradient_boosting':
        best_model, best_params = tune_gradient_boosting(
            X_train_processed, y_train,
            n_iter=n_iter, cv=cv, random_state=random_state, verbose=verbose
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    # Evaluate on validation
    y_val_pred = best_model.predict(X_val_processed)
    val_mae = mean_absolute_error(y_val, y_val_pred)

    if verbose:
        print(f"\nValidation MAE: {val_mae:.3f} kg·cm²")

    # Optionally evaluate on test
    test_mae = None
    if X_test is not None and y_test is not None:
        y_test_pred = best_model.predict(X_test_processed)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        if verbose:
            print(f"Test MAE: {test_mae:.3f} kg·cm²")

    return best_model, best_params, val_mae, test_mae


def print_linear_formula(
    model: LinearRegression,
    feature_names: List[str],
    target_name: str = "SW"
) -> Dict[str, float]:
    """Print the discovered linear formula from a fitted LinearRegression model.

    Args:
        model: Fitted LinearRegression model
        feature_names: List of feature names used in the model
        target_name: Name of target variable for display. Default: "SW"

    Returns:
        Dictionary of coefficients including 'intercept'

    Examples:
        >>> coeffs = print_linear_formula(linear_model, ['phys_moi', 'phys_beam'])
        SW = 0.0006 * phys_moi + 0.0007 * phys_beam + 70.3
    """
    # Create coefficients dictionary
    coeffs = {feat: coef for feat, coef in zip(feature_names, model.coef_)}
    coeffs['intercept'] = model.intercept_

    # Build formula string
    formula_parts = [f"{model.coef_[i]:.4f} * {feat}"
                     for i, feat in enumerate(feature_names)]
    formula = f"{target_name} = " + " + ".join(formula_parts) + f" + {model.intercept_:.1f}"

    print("\nDiscovered Linear Formula:")
    print(formula)

    return coeffs


# ==============================================================================
# MULTI-MODEL COMPARISON
# ==============================================================================

def compare_multiple_models(
    models_dict: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    verbose: bool = True
) -> pd.DataFrame:
    """Run multiple models and return a comparison leaderboard.

    This utility runs experiments across multiple models and returns
    a sorted leaderboard by validation MAE.

    Args:
        models_dict: Dictionary mapping model names to sklearn model instances
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        verbose: Whether to print progress for each model. Default: True

    Returns:
        DataFrame with columns ['Model', 'Train MAE', 'Val MAE', 'Gap']
        sorted by validation MAE (best first)

    Examples:
        >>> models = {
        ...     'Linear OLS': LinearRegression(),
        ...     'Ridge': Ridge(alpha=1.0),
        ...     'GBM': GradientBoostingRegressor()
        ... }
        >>> leaderboard = compare_multiple_models(
        ...     models, X_train, y_train, X_val, y_val
        ... )
    """
    experiment_log = []

    for model_name, model in models_dict.items():
        _, metrics = run_experiment(
            model, model_name,
            X_train, y_train,
            X_val, y_val,
            verbose=verbose
        )
        experiment_log.append(metrics)

    # Create and sort leaderboard
    leaderboard = pd.DataFrame(experiment_log).sort_values(by='Val MAE')

    return leaderboard


def create_standard_model_suite() -> Dict[str, Any]:
    """Create a standard suite of models for comparison.

    Returns a dictionary of commonly used regression models with
    sensible default hyperparameters for small-to-medium datasets.

    Returns:
        Dictionary mapping model names to unfitted sklearn model instances

    Examples:
        >>> models = create_standard_model_suite()
        >>> leaderboard = compare_multiple_models(
        ...     models, X_train, y_train, X_val, y_val
        ... )
    """
    # Kernels for Gaussian Processes
    kernel_rbf = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    kernel_poly = 1.0 * DotProduct(sigma_0=1.0)**2 + WhiteKernel(noise_level=1.0)

    models = {
        # Linear Family
        "Linear OLS": LinearRegression(),
        "Ridge CV": RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5),
        "Lasso CV": LassoCV(cv=5, max_iter=5000, random_state=42),
        "ElasticNet CV": ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0],
            cv=5, max_iter=5000, random_state=42,
        ),

        # Non-Parametric / Distance Based
        "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5),

        # Support Vector Machines
        "SVR (RBF Kernel)": SVR(kernel='rbf', C=10, epsilon=0.1),
        "SVR (Poly Deg=2)": SVR(kernel='poly', degree=2, C=10, epsilon=0.1),
        "SVR (Poly Deg=3)": SVR(kernel='poly', degree=3, C=10, epsilon=0.1),
        "SVR (Linear)": SVR(kernel='linear', C=10, epsilon=0.1),

        # Ensembles (Tree Based)
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=5,
            max_features=0.5, random_state=42, criterion='absolute_error',
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10,
            random_state=42, loss='absolute_error',
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=2, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.0, reg_lambda=0.0,
            objective='reg:absoluteerror',
            random_state=42, verbosity=0,
        ),
        # Gaussian Processes
        "Gaussian Process (RBF)": GaussianProcessRegressor(
            kernel=kernel_rbf, n_restarts_optimizer=5, random_state=42
        ),
        "Gaussian Process (Poly-like)": GaussianProcessRegressor(
            kernel=kernel_poly, n_restarts_optimizer=5, random_state=42
        )
    }

    return models
