"""
features.py
-----------
Shared preprocessing + feature-engineering code.

The SAME functions are imported by train_model.py (training) and app.py
(deployment) so that the model sees identical features at training and
inference time (prevents training/serving skew).
"""
import re
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Column definitions
# ----------------------------------------------------------------------------
TARGET = "lung_cancer"

# 15 raw predictor attributes (after name standardisation)
RAW_FEATURES = [
    "gender", "age", "smoking", "yellow_fingers", "anxiety", "peer_pressure",
    "chronic_disease", "fatigue", "allergy", "wheezing", "alcohol_consuming",
    "coughing", "shortness_of_breath", "swallowing_difficulty", "chest_pain",
]
# NOTE: the survey file has 15 predictor columns (gender + age + 13 yes/no
# symptoms/habits) + the target = 16 columns.

BINARY_FEATURES = [c for c in RAW_FEATURES if c not in ("gender", "age")]

ENGINEERED_FEATURES = [
    "smoking_risk", "lifestyle_risk", "respiratory_risk", "psychological_risk",
    "physical_risk", "total_risk_score", "age_risk",
]
MODEL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

# Weights used for the clinical composite score. They are fixed by domain
# reasoning (NOT fitted to the target), so computing them row-wise cannot leak
# information from the test set.
TOTAL_RISK_WEIGHTS = {
    "smoking_risk": 2.0,
    "respiratory_risk": 1.5,
    "physical_risk": 1.0,
    "psychological_risk": 1.0,
    "chronic_disease": 1.0,
    "allergy": 0.5,
    "alcohol_consuming": 0.5,
}

# ----------------------------------------------------------------------------
# Step 1: standardise column names
# ----------------------------------------------------------------------------
def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """'CHRONIC DISEASE' -> 'chronic_disease', 'FATIGUE ' -> 'fatigue' ..."""
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    return df


# ----------------------------------------------------------------------------
# Step 2: missing values + encoding
# ----------------------------------------------------------------------------
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Median for numeric columns, mode for categorical columns."""
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])
    return df


_YES = {"yes", "y", "true", "2", "2.0"}
_NO = {"no", "n", "false", "1", "1.0", "0", "0.0"}


def _to_binary(value):
    """Survey coding: 2 = YES, 1 = NO (also accepts YES/NO text)."""
    s = str(value).strip().lower()
    if s in _YES:
        return 1
    if s in _NO:
        return 0
    raise ValueError(f"Cannot interpret '{value}' as YES/NO")


def _to_gender(value):
    s = str(value).strip().lower()
    if s in ("m", "male", "0"):
        return 0
    if s in ("f", "female", "1"):
        return 1
    raise ValueError(f"Cannot interpret gender '{value}' (use M or F)")


def encode(df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    """Gender M=0/F=1, symptoms 1/2 -> 0/1, target NO=0/YES=1."""
    df = df.copy()
    df["gender"] = df["gender"].map(_to_gender)
    for c in BINARY_FEATURES:
        df[c] = df[c].map(_to_binary)
    df["age"] = pd.to_numeric(df["age"], errors="raise")
    if with_target and TARGET in df.columns:
        df[TARGET] = df[TARGET].map(lambda v: 1 if str(v).strip().upper() == "YES" else 0)
    return df


# ----------------------------------------------------------------------------
# Step 3: clinical feature engineering
# ----------------------------------------------------------------------------
def age_category(age: float) -> int:
    """0: <40, 1: 40-54, 2: 55-64, 3: >=65"""
    if age < 40:
        return 0
    if age < 55:
        return 1
    if age < 65:
        return 2
    return 3


def add_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the 7 engineered features (input must already be encoded 0/1)."""
    df = df.copy()
    df["smoking_risk"] = df["smoking"] + df["yellow_fingers"]
    df["lifestyle_risk"] = df["smoking"] + df["alcohol_consuming"] + df["yellow_fingers"]
    df["respiratory_risk"] = df["coughing"] + df["shortness_of_breath"] + df["wheezing"]
    df["psychological_risk"] = df["anxiety"] + df["peer_pressure"]
    df["physical_risk"] = df["fatigue"] + df["chest_pain"] + df["swallowing_difficulty"]
    df["total_risk_score"] = sum(
        w * df[c] for c, w in TOTAL_RISK_WEIGHTS.items()
    )
    df["age_risk"] = df["age"].map(age_category)
    return df


def prepare_dataframe(raw: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    """Full pipeline: names -> missing -> encode -> engineer."""
    df = standardise_columns(raw)
    df = handle_missing(df)
    df = encode(df, with_target=with_target)
    return add_risk_features(df)


def validate_inputs(df: pd.DataFrame) -> None:
    """Raise ValueError for impossible / missing inputs (used by the web app)."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    if not df["age"].between(1, 120).all():
        raise ValueError("Age must be a number between 1 and 120")
