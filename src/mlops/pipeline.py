"""Пайплайн для прогноза цены жилья."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _numeric_values(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.apply(pd.to_numeric, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan)


def _categorical_values(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame.astype("string")
    return values.astype(object).where(values.notna(), np.nan)


def build_pipeline(random_state: int = 42) -> Pipeline:
    numeric = Pipeline([
        ("convert", FunctionTransformer(_numeric_values)),
        ("impute", SimpleImputer(strategy="median")),
    ])
    categorical = Pipeline([
        ("convert", FunctionTransformer(_categorical_values)),
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    regressor = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocess", preprocessing),
        ("regressor", regressor),
    ])
