"""Ranking metrics vs calibration metrics.

AUC answers: if I pick one defaulter and one non-defaulter at random, how often
does the model give the defaulter the higher score?  It only cares about ORDER.
Multiply every score by 0.5 and AUC does not change.

Brier score = mean of (p - y)^2. Log loss = -mean of y log p + (1-y) log(1-p).
Both punish wrong probability VALUES, so they do change if you halve the scores.

ECE (expected calibration error): sort loans into bins by predicted p, and in
each bin compare the average prediction with the actual default rate.
ECE = sum over bins of (bin share) * |avg predicted - observed rate|.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count bins (quantiles of p), so every bin has enough loans."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    t = df.groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
    return t.reset_index()


def ece(y, p, n_bins: int = 10) -> float:
    t = reliability_table(y, p, n_bins)
    w = t["n"] / t["n"].sum()
    return float((w * (t["p_mean"] - t["y_rate"]).abs()).sum())


def score_all(y, p) -> dict:
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p),
        "mean_pred": float(p.mean()),
        "default_rate": float(np.mean(y)),
    }
