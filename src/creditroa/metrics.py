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


def return_reliability(exp_ret, realized, n_bins: int = 10) -> pd.DataFrame:
    """Same idea as reliability_table, but for the quantity the DECISION uses:
    predicted expected return E[r] vs the return the loans actually made.
    gap = realized - predicted. Positive gap: the model was too pessimistic."""
    df = pd.DataFrame({"er": np.asarray(exp_ret), "r": np.asarray(realized)})
    df["bin"] = pd.qcut(df["er"].rank(method="first"), n_bins, labels=False)
    t = df.groupby("bin").agg(er_mean=("er", "mean"), r_mean=("r", "mean"), n=("r", "size"))
    t["gap"] = t["r_mean"] - t["er_mean"]
    return t.reset_index()


def return_calibration_summary(exp_ret, realized) -> dict:
    """Least-squares line  realized = a + b * E[r].
    Perfect return calibration: a = 0 and b = 1 (the points sit on the diagonal).
    b < 1 means predicted returns are too spread out; a > 0 with b near 1 means
    a constant pessimistic bias."""
    er, r = np.asarray(exp_ret, dtype=float), np.asarray(realized, dtype=float)
    b, a = np.polyfit(er, r, 1)
    return {"intercept": float(a), "slope": float(b),
            "mean_predicted": float(er.mean()), "mean_realized": float(r.mean()),
            "mean_gap": float(r.mean() - er.mean())}


def gap_by_group(exp_ret, realized, groups, low_quantile: float = 0.2) -> pd.DataFrame:
    """Among the loans the model likes LEAST (bottom `low_quantile` of E[r],
    the ones near the decline line), average gap per group (e.g. LC grade).
    Used to test the missing-information idea: if LC knew something good about
    some of these borrowers, the gap is positive for the better LC grades."""
    df = pd.DataFrame({"er": np.asarray(exp_ret), "r": np.asarray(realized),
                       "g": np.asarray(groups)})
    low = df[df["er"] <= df["er"].quantile(low_quantile)]
    t = low.groupby("g").agg(n=("r", "size"), er_mean=("er", "mean"), r_mean=("r", "mean"))
    t["gap"] = t["r_mean"] - t["er_mean"]
    return t[t["n"] >= 100].reset_index().rename(columns={"g": "group"})
