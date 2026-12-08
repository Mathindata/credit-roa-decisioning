"""Two probability-of-default models and a calibrator.

GLM: logistic regression. P(default | x) = 1 / (1 + exp(-(b0 + b.x))).
     Each coefficient has a plain meaning: the change in log-odds of default
     per unit of a (standardized) feature. Credit teams and regulators like it.

XGB: gradient boosted trees. A sum of many small trees, each one fit to the
     errors of the ones before. Captures interactions (e.g. high DTI hurts more
     at low income) without us writing them by hand.

Calibrator: isotonic regression, fit on a LATER time period than training.
     It learns a non-decreasing map  raw score -> observed default rate,
     so that "predicted 0.10" really means "about 10 in 100 default".
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE


def _onehot():
    # min_frequency groups rare categories (e.g. tiny states) into one bucket
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                         sparse_output=False)


def build_glm(num, cat) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", _onehot(), cat),
    ])
    clf = LogisticRegression(C=0.5, max_iter=2000)
    return Pipeline([("pre", pre), ("clf", clf)])


def build_xgb(num, cat, n_estimators: int = 600) -> Pipeline:
    # Trees handle missing values natively and need no scaling.
    pre = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", _onehot(), cat),
    ])
    clf = XGBClassifier(
        n_estimators=n_estimators, learning_rate=0.03, max_depth=4,
        min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5.0, eval_metric="logloss", tree_method="hist",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


class IsotonicCalibrator:
    """Monotone map from raw model probability to calibrated probability."""

    def __init__(self):
        self.iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip")

    def fit(self, p_raw, y):
        self.iso.fit(np.asarray(p_raw), np.asarray(y))
        return self

    def transform(self, p_raw):
        return self.iso.predict(np.asarray(p_raw))


class ScoringModel:
    """What gets saved and served: features -> raw p -> calibrated p."""

    def __init__(self, pipeline, calibrator=None, num=None, cat=None, name="model"):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.num, self.cat, self.name = num, cat, name

    def predict_raw(self, X):
        return self.pipeline.predict_proba(X[self.num + self.cat])[:, 1]

    def predict(self, X):
        p = self.predict_raw(X)
        return self.calibrator.transform(p) if self.calibrator is not None else p
