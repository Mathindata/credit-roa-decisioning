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
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import MONOTONE, RANDOM_STATE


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


class XGBPipeline(Pipeline):
    """Preprocess + XGBoost. With monotone=True, the constraint vector is built
    at fit time, because its length must equal the number of columns AFTER
    one-hot encoding, which is only known once the encoder has seen the data."""

    def __init__(self, steps, monotone: bool = False, **kw):
        super().__init__(steps, **kw)
        self.monotone = monotone

    def fit(self, X, y=None, **params):
        if self.monotone:
            pre = self.named_steps["pre"]
            pre.fit(X)
            names = pre.get_feature_names_out()
            cons = tuple(MONOTONE.get(n.split("__", 1)[1], 0) if n.startswith("num__") else 0
                         for n in names)
            self.named_steps["clf"].set_params(monotone_constraints=cons)
        return super().fit(X, y, **params)


def build_xgb(num, cat, n_estimators: int = 600, monotone: bool = False) -> Pipeline:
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
    return XGBPipeline([("pre", pre), ("clf", clf)], monotone=monotone)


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

    def set_background(self, X):
        """Average preprocessed row of the training data (reference point for GLM reasons)."""
        self.background = np.asarray(self.pipeline.named_steps["pre"].transform(X[self.num + self.cat])).mean(axis=0)
        return self

    # ------------------------------------------------------------ reasons
    def _source_of(self):
        """Map each column after preprocessing back to the original feature."""
        names = self.pipeline.named_steps["pre"].get_feature_names_out()
        out = []
        for n in names:
            block, rest = n.split("__", 1)
            if block == "num":
                out.append(rest.replace("missingindicator_", ""))
            else:  # one-hot column "purpose_credit_card" -> "purpose"
                out.append(next((c for c in sorted(self.cat, key=len, reverse=True)
                                 if rest.startswith(c + "_")), rest))
        return np.array(out)

    def contributions(self, X) -> pd.DataFrame:
        """Each feature's push on the log-odds of default, one row per applicant.

        XGBoost: exact TreeSHAP values (built into xgboost, pred_contribs=True).
          They add up: bias + sum of contributions = raw log-odds.
        GLM: coefficient * (value - training average), the same additive idea.
          Centering matters for one-hot columns: without it, every applicant in
          the most common category would get a large "reason" for nothing.
        One-hot columns are summed back into their original feature."""
        pre = self.pipeline.named_steps["pre"]
        clf = self.pipeline.named_steps["clf"]
        Z = pre.transform(X[self.num + self.cat])
        if hasattr(clf, "get_booster"):
            import xgboost as xgb
            c = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
        else:
            ref = getattr(self, "background", None)
            c = (Z - (ref if ref is not None else 0.0)) * clf.coef_[0]
        src = self._source_of()
        df = pd.DataFrame(c, columns=src)
        return df.T.groupby(level=0).sum().T

    def reasons(self, X, top: int = 3) -> list[list[tuple[str, float]]]:
        """Top features that RAISED this applicant's predicted risk."""
        c = self.contributions(X)
        out = []
        for _, row in c.iterrows():
            pos = row[row > 0].sort_values(ascending=False).head(top)
            out.append([(k, float(v)) for k, v in pos.items()])
        return out
