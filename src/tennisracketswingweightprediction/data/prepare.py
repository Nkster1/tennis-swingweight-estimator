"""Prepare the swingweight dataset: clean, feature-engineer, and split once.

This is the upstream data step for the standardized experiment workflow. It
reproduces the cleaning and feature engineering that used to live inline in the
notebooks, then writes a deterministic, stratified train/test split to disk.

Scaling/encoding is intentionally *not* done here — that stays inside the
per-fold pipeline so cross-validation remains leakage-safe. The split is
deterministic (``random_state``), so the CSV outputs are gitignored and
regenerated on demand by :func:`load_swingweight_split`.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from ..supervised_utils import (
    engineer_interaction_features,
    engineer_physics_features,
)

RAW_CSV = "data/racquet_data.csv"
OUT_DIR = "data/processed"
TARGET = "swingweight"
BASE_FEATURES = ["mfg", "headsize", "length", "weight", "balance"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize manufacturer labels and drop the under-represented brand.

    Mirrors the cleaning previously done inline in the supervised notebook.
    """
    df = df.copy()
    df["mfg"] = df["mfg"].replace({"Pro Kennex": "ProKennex"})
    df = df[df["mfg"] != "Lacoste"]
    return df


def prepare_swingweight_split(
    raw_csv: str = RAW_CSV,
    out_dir: str = OUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    """Clean, feature-engineer, and write a stratified train/test split.

    Args:
        raw_csv: Path to the raw racquet CSV.
        out_dir: Directory to write ``train.csv`` and ``test.csv``.
        test_size: Hold-out fraction.
        random_state: Seed for the stratified split (deterministic output).
    """
    df = pd.read_csv(raw_csv)
    df = _clean(df)
    df = df[BASE_FEATURES + [TARGET]].copy()
    df = engineer_physics_features(df)
    df = engineer_interaction_features(df)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=df["mfg"],
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out / "train.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)


def load_swingweight_split(
    out_dir: str = OUT_DIR,
    target: str = TARGET,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Load the pre-split data, preparing it first if the files are missing.

    Single entry point for experiment notebooks.

    Args:
        out_dir: Directory holding ``train.csv`` / ``test.csv``.
        target: Target column name.

    Returns:
        ``(X_train, y_train, X_test, y_test, mfg_train)`` where the X frames hold
        all engineered feature columns (target dropped) and ``mfg_train`` is the
        training manufacturer series for stratified cross-validation.
    """
    out = Path(out_dir)
    if not (out / "train.csv").exists() or not (out / "test.csv").exists():
        prepare_swingweight_split(out_dir=out_dir)

    train_df = pd.read_csv(out / "train.csv")
    test_df = pd.read_csv(out / "test.csv")

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]
    mfg_train = X_train["mfg"]
    return X_train, y_train, X_test, y_test, mfg_train
