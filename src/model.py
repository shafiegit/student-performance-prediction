"""Shared feature contract and estimators."""
from math import floor, isfinite
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from .data import FEATURES

SEED = 42
PRIMARY = "Linear Regression"
BANDS = ["Under 2", "2 to <5", "5 to 10", "Over 10"]


def profile(hours, attendance, sessions, first, second):
    for label, value, hi in zip(["Study hours", "Attendance", "Sessions", "Period 1", "Period 2"],
                                [hours, attendance, sessions, first, second], [24, 100, 10000, 100, 100]):
        if not isfinite(value) or not 0 <= value <= hi:
            raise ValueError(f"{label} must be between 0 and {hi}.")
    if sessions < 1 or int(sessions) != sessions:
        raise ValueError("Scheduled sessions must be a positive whole number.")
    missed = floor((100 - attendance) * sessions / 100 + 0.5)
    if missed > 93:
        raise ValueError("More than 93 absences falls outside UCI's documented domain.")
    weekly = hours * 7
    band = 1 if weekly < 2 else 2 if weekly < 5 else 3 if weekly <= 10 else 4
    return pd.DataFrame([[band, missed, first, second]], columns=FEATURES)


def pipelines():
    estimators = {PRIMARY: LinearRegression(),
                  "Decision Tree": DecisionTreeRegressor(min_samples_leaf=8, random_state=SEED),
                  "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=3,
                                                         random_state=SEED, n_jobs=1)}
    for name, estimator in estimators.items():
        bands = make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(categories=[[1, 2, 3, 4]], drop="first",
                                            handle_unknown="error", sparse_output=False))
        prep = ColumnTransformer([("band", bands, ["study_band"]),
                                  ("numeric", SimpleImputer(strategy="median"), FEATURES[1:])])
        yield name, make_pipeline(prep, estimator)


def score(model, x):
    return np.clip(model.predict(x), 0, 100)
