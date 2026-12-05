import pandas as pd
import logging
from sklearn.model_selection import train_test_split
from typing import List, Tuple

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    PowerTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.compose import ColumnTransformer

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


# Assume target preprocessor function from previous steps is available
def create_and_apply_target_preprocessor(df: pd.DataFrame) -> tuple:
    target_preprocessor = Pipeline(steps=[("transformer", PowerTransformer())])
    processed_data = target_preprocessor.fit_transform(df)
    return target_preprocessor, processed_data


def train_and_evaluate_models(
    X_train: np.ndarray,
    y_train_processed: np.ndarray,
    X_val: np.ndarray,
    y_val_processed: np.ndarray,
    feature_names: list,
    target_preprocessor: Pipeline,
) -> tuple:
    """
    Trains and evaluates models, reporting metrics on the original target scale.

    Args:
        X_train (np.ndarray): Processed training features.
        y_train_processed (np.ndarray): Processed training targets.
        X_val (np.ndarray): Processed validation features.
        y_val_processed (np.ndarray): Processed validation targets.
        feature_names (list): List of feature names for coefficient analysis.
        target_preprocessor (Pipeline): The fitted pipeline for the target variables.

    Returns:
        tuple: A tuple containing coefficients and metrics DataFrames.
    """
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
    }

    # Train models on the PROCESSED targets
    for name, model in models.items():
        model.fit(X_train, y_train_processed)

    # Create coefficients DataFrame (only for the first target for simplicity)
    coefficients_df = pd.DataFrame(
        {name: model.coef_[0] for name, model in models.items()}, index=feature_names
    )

    metrics_data = []
    for name, model in models.items():
        # Make predictions (these are on the TRANSFORMED scale)
        y_train_pred_processed = model.predict(X_train)
        y_val_pred_processed = model.predict(X_val)

        # KEY STEP: Inverse transform targets and predictions to the ORIGINAL scale
        y_train_orig = target_preprocessor.inverse_transform(y_train_processed)
        y_val_orig = target_preprocessor.inverse_transform(y_val_processed)
        y_train_pred_orig = target_preprocessor.inverse_transform(
            y_train_pred_processed
        )
        y_val_pred_orig = target_preprocessor.inverse_transform(y_val_pred_processed)

        # Calculate metrics on the ORIGINAL scale data
        metrics = {
            "Model": name,
            "Train MAE": mean_absolute_error(y_train_orig, y_train_pred_orig),
            "Train R2": r2_score(y_train_orig, y_train_pred_orig),
            "Train RMSE": np.sqrt(mean_squared_error(y_val_orig, y_val_pred_orig)),
            "Val MAE": mean_absolute_error(y_val_orig, y_val_pred_orig),
            "Val R2": r2_score(y_val_orig, y_val_pred_orig),
            # RMSE is the square root of MSE
            "Val RMSE": np.sqrt(mean_squared_error(y_val_orig, y_val_pred_orig)),
        }
        metrics_data.append(metrics)

    metrics_df = pd.DataFrame(metrics_data).set_index("Model")
    return coefficients_df, metrics_df


# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def clean_racket_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the racket dataset by handling duplicates and standardizing names.

    This function performs the following cleaning steps:
    1. Removes any fully duplicate rows.
    2. Trims leading/trailing whitespace from the 'mfg' column.
    3. Consolidates inconsistent manufacturer names (e.g., 'Pro Kennex').

    Args:
        df (pd.DataFrame): The raw pandas DataFrame of racket data.

    Returns:
        pd.DataFrame: A cleaned and processed pandas DataFrame.
    """
    logger = logging.getLogger(__name__)
    logger.info("Starting data cleaning process...")

    # Work on a copy to avoid modifying the original DataFrame
    cleaned_df = df.copy()

    cleaned_df = cleaned_df[cleaned_df["mfg"] != "Lacoste"]

    # 1. Remove duplicate rows
    initial_rows = len(cleaned_df)
    cleaned_df.drop_duplicates(inplace=True)
    rows_after_duplicates = len(cleaned_df)
    if initial_rows > rows_after_duplicates:
        logger.info(f"Removed {initial_rows - rows_after_duplicates} duplicate rows.")

    # 2. Standardize 'mfg' (manufacturer) column
    # Trim whitespace from manufacturer names
    cleaned_df["mfg"] = cleaned_df["mfg"].str.strip()

    # Consolidate inconsistent names
    replacements = {"Pro Kennex": "ProKennex"}
    cleaned_df["mfg"] = cleaned_df["mfg"].replace(replacements)
    logger.info(f"Standardized manufacturer names. Consolidated: {replacements}")

    logger.info("Data cleaning process finished.")
    return cleaned_df


def perform_full_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    stratify_col: str = "mfg",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Performs a stratified train, validation, and test split.

    Args:
        df (pd.DataFrame): The cleaned input DataFrame.
        feature_cols (List[str]): Column names for features (X).
        target_cols (List[str]): Column names for targets (y).
        stratify_col (str): The column to use for stratification.
        val_size (float): The proportion of the dataset for the validation set.
        test_size (float): The proportion of the dataset for the test set.
        random_state (int): The seed for reproducibility.

    Returns:
        A tuple containing X_train, X_val, X_test, y_train, y_val, and y_test.
    """
    X = df[feature_cols]
    y = df[target_cols]

    # Step 1: Split into training and a temporary set (validation + test)
    # The size of the temp set is the sum of the validation and test sizes.
    temp_size = val_size + test_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=temp_size, random_state=random_state, stratify=df[stratify_col]
    )

    # Step 2: Split the temporary set into validation and test sets
    # The new test_size is relative to the temporary set's size.
    new_test_size = test_size / temp_size
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=new_test_size,
        random_state=random_state,
        stratify=X_temp[stratify_col],  # Stratify on the temp set
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def create_and_apply_preprocessor(
    df: pd.DataFrame,
    numeric_features: List[str] = ["headsize", "length", "weight", "balance"],
    categorical_features: List[str] = ["racquet", "mfg"],
) -> Tuple[ColumnTransformer, np.ndarray]:
    """Builds and applies a preprocessing pipeline to a dataframe.

    This function creates a scikit-learn ColumnTransformer that:
    1. Imputes and power-transforms numerical features.
    2. Imputes and one-hot encodes categorical features.

    It fits the transformer to the input data and returns the fitted
    transformer along with the transformed data.

    Args:
        df (pd.DataFrame): The input training dataframe.
        numeric_features (List[str]): List of numerical column names.
        categorical_features (List[str]): List of categorical column names.

    Returns:
        Tuple[ColumnTransformer, np.ndarray]: A tuple containing:
            - preprocessor: The fitted ColumnTransformer object.
            - processed_data: The transformed data as a NumPy array.
    """
    # Define the preprocessing pipeline for numerical data
    numeric_transformer = Pipeline(steps=[("transformer", RobustScaler())])

    # Define the preprocessing pipeline for categorical data
    categorical_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )

    # Combine preprocessing steps into a single object
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="passthrough",
    )

    # Fit the preprocessor to the data and transform it
    processed_data = preprocessor.fit_transform(df)

    return preprocessor, processed_data


def create_and_apply_target_preprocessor(
    df: pd.DataFrame,
) -> Tuple[Pipeline, np.ndarray]:
    """Builds and applies a preprocessing pipeline to the target variables.

    This function creates a scikit-learn Pipeline that:
    1. Imputes missing values using the median.
    2. Applies a PowerTransformer to make the data more Gaussian.

    It fits the pipeline to the input data and returns the fitted
    pipeline along with the transformed data.

    Args:
        df (pd.DataFrame): The input target dataframe (e.g., y_train).

    Returns:
        Tuple[Pipeline, np.ndarray]: A tuple containing:
            - target_preprocessor: The fitted Pipeline object.
            - processed_data: The transformed data as a NumPy array.
    """
    # Define the preprocessing pipeline for the numerical targets
    target_preprocessor = Pipeline(steps=[("transformer", PowerTransformer())])

    # Fit the preprocessor to the data and transform it
    processed_data = target_preprocessor.fit_transform(df)

    return target_preprocessor, processed_data
