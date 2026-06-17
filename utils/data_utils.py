"""
Data utilities for the Privacy-Preserving ML demo.
Uses the Pima Indians Diabetes dataset (available from Kaggle):
  https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

If the file is not present, a realistic synthetic version is generated
so the demo works out-of-the-box without a Kaggle account.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI",
    "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"
KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database"
)


def _generate_synthetic_diabetes(n=768, seed=42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors the statistical properties
    of the real Pima Indians Diabetes Database.
    """
    rng = np.random.RandomState(seed)

    # --- Diabetic patients (class 1) ---
    n1 = int(n * 0.35)
    d = {
        "Pregnancies":              rng.poisson(4, n1),
        "Glucose":                  rng.normal(141, 31, n1).clip(70, 200),
        "BloodPressure":            rng.normal(70, 12, n1).clip(40, 120),
        "SkinThickness":            rng.normal(33, 11, n1).clip(10, 60),
        "Insulin":                  rng.exponential(160, n1).clip(20, 600),
        "BMI":                      rng.normal(35.1, 7.1, n1).clip(18, 67),
        "DiabetesPedigreeFunction": rng.exponential(0.55, n1).clip(0.08, 2.42),
        "Age":                      rng.normal(37, 11, n1).clip(21, 81),
        "Outcome":                  np.ones(n1, int),
    }
    df_pos = pd.DataFrame(d)

    # --- Non-diabetic patients (class 0) ---
    n0 = n - n1
    d = {
        "Pregnancies":              rng.poisson(3, n0),
        "Glucose":                  rng.normal(110, 26, n0).clip(60, 200),
        "BloodPressure":            rng.normal(68, 11, n0).clip(40, 120),
        "SkinThickness":            rng.normal(26, 10, n0).clip(10, 60),
        "Insulin":                  rng.exponential(80, n0).clip(15, 400),
        "BMI":                      rng.normal(30.3, 7.5, n0).clip(18, 67),
        "DiabetesPedigreeFunction": rng.exponential(0.43, n0).clip(0.08, 2.42),
        "Age":                      rng.normal(31, 11, n0).clip(21, 81),
        "Outcome":                  np.zeros(n0, int),
    }
    df_neg = pd.DataFrame(d)

    df = (
        pd.concat([df_pos, df_neg], ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )

    # Cast integer columns
    for col in ["Pregnancies", "Age", "Outcome"]:
        df[col] = df[col].astype(int)
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin"]:
        df[col] = df[col].round().astype(int)
    for col in ["BMI", "DiabetesPedigreeFunction"]:
        df[col] = df[col].round(2)

    return df


def load_dataset(csv_path: str = None) -> pd.DataFrame:
    """
    Load the diabetes dataset from disk if available, otherwise generate synthetic data.
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = _generate_synthetic_diabetes()
    return df


def preprocess(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """
    Clean and split data into train / test sets.
    Replaces physiologically impossible zero values with median.
    """
    zero_impute = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_impute:
        if col in df.columns:
            median = df[df[col] != 0][col].median()
            df[col] = df[col].replace(0, median)

    X = df[FEATURE_NAMES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_statistics(df: pd.DataFrame) -> dict:
    """Return summary statistics for the dashboard."""
    return {
        "n_samples": len(df),
        "n_features": len(FEATURE_NAMES),
        "positive_rate": round(df[TARGET].mean() * 100, 1),
        "feature_names": FEATURE_NAMES,
        "means": {col: round(df[col].mean(), 2) for col in FEATURE_NAMES},
        "stds": {col: round(df[col].std(), 2) for col in FEATURE_NAMES},
        "kaggle_url": KAGGLE_DATASET_URL,
    }
