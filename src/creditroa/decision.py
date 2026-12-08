"""From a default probability to an approve/decline decision.

Step 1. Return if the loan is repaid, r_good.
        A repaid loan earns interest, but many borrowers pay early, so the
        realized return is less than the full schedule. We learn
        r_good(rate) = a + b * int_rate  from repaid loans in the training years.

Step 2. Return if the loan defaults, r_bad.
        A defaulted loan loses part of the principal after some payments and
        recoveries. We use the average realized return of defaulted training loans.

Step 3. Expected return per dollar lent, for one loan with default probability p:
            E[r] = (1 - p) * r_good(rate) + p * r_bad
        Expected profit = loan amount * E[r].
        This is linear in p. That is exactly why calibration matters: an error of
        0.05 in p moves E[r] by 0.05 * (r_good - r_bad), roughly 4 cents per dollar.

Step 4. Cost of funds. The money lent is not free. If funding costs c per
        dollar over the life of the loan, the net profit of a loan is
            net = A * (r - c)
        so a loan adds to expected net profit exactly when E[r] > c.

Step 5. Rule: approve if E[r] >= h  (h = hurdle).
        If p is well calibrated, the best hurdle is h = c (from Step 4).
        We still pick h on the validation year by maximizing REALIZED net profit,
        and compare it with c: if they are close, the probabilities can be
        trusted as numbers. Then we report it once on the test year.
        Without a cost of funds (c = 0), every loan with E[r] > 0 is worth
        taking, and since LC already priced risk into the rate, almost every
        LC-approved loan passes: the model then has nothing to decline.

Optional, LTV. Lending Club has no repeat-customer id, so customer lifetime
value cannot be learned from this data. customer_ltv() shows the structure
with stated assumptions: a customer who repays comes back with probability q,
each later loan is worth about the same, and each cycle is discounted by d:
            LTV = V + sum_{k=1..H} (d * q * (1 - p))^k * V
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ProfitModel:
    def fit(self, df: pd.DataFrame):
        good = df[df["y"] == 0]
        bad = df[df["y"] == 1]
        x, r = good["int_rate"].to_numpy(), good["realized_return"].to_numpy()
        self.b, self.a = np.polyfit(x, r, 1)  # r_good = a + b * rate
        self.r_bad = float(bad["realized_return"].mean())
        return self

    def r_good(self, int_rate):
        return self.a + self.b * np.asarray(int_rate, dtype=float)

    def expected_return(self, p, int_rate):
        p = np.asarray(p, dtype=float)
        return (1 - p) * self.r_good(int_rate) + p * self.r_bad

    def to_dict(self):
        return {"a": float(self.a), "b": float(self.b), "r_bad": self.r_bad}


class ReturnCalibrator:
    """Isotonic map  E[r] -> calibrated E[r], fit on the validation year.

    Fit with each loan weighted by its amount, because profit is counted in
    dollars. The map is non-decreasing, so it keeps the order of loans: it does
    not change which loans are approved at a matching hurdle. What it changes is
    the MEANING of the number: after calibration the best hurdle should be close
    to the cost of funds, and expected_profit is an honest dollar estimate."""

    def fit(self, exp_ret, realized, weight=None):
        from sklearn.isotonic import IsotonicRegression
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self.iso.fit(np.asarray(exp_ret), np.asarray(realized), sample_weight=weight)
        return self

    def transform(self, exp_ret):
        return self.iso.predict(np.asarray(exp_ret, dtype=float))


def customer_ltv(expected_profit, p, repeat_prob=0.0, discount=0.9, horizon=5):
    """Value of the first loan plus discounted expected repeat loans."""
    g = discount * repeat_prob * (1 - np.asarray(p, dtype=float))
    future = sum(g ** k for k in range(1, horizon + 1))
    return np.asarray(expected_profit) * (1 + future)


def policy_table(df: pd.DataFrame, exp_ret, cost: float = 0.0, hurdles=None) -> pd.DataFrame:
    """For each hurdle h: what would we have approved, and what did those loans
    actually earn?  Uses REALIZED profit, so it is an honest backtest.
    cost = funding cost per dollar lent over the loan's life."""
    if hurdles is None:
        hurdles = np.round(np.arange(-0.30, 0.30001, 0.0025), 4)
    funded = df["funded_amnt"].to_numpy()
    profit = df["profit"].to_numpy()
    y = df["y"].to_numpy()
    rows = []
    for h in hurdles:
        m = exp_ret >= h
        n = int(m.sum())
        rows.append({
            "hurdle": float(h),
            "approval_rate": n / len(df),
            "n_approved": n,
            "default_rate": float(y[m].mean()) if n else np.nan,
            "total_profit": float(profit[m].sum()),
            "roa": float(profit[m].sum() / funded[m].sum()) if n else np.nan,
            "net_profit": float((profit[m] - cost * funded[m]).sum()),
            "net_roa": float(profit[m].sum() / funded[m].sum() - cost) if n else np.nan,
        })
    return pd.DataFrame(rows)


def approve_all(df: pd.DataFrame, cost: float = 0.0) -> dict:
    roa = float(df["profit"].sum() / df["funded_amnt"].sum())
    return {
        "approval_rate": 1.0,
        "default_rate": float(df["y"].mean()),
        "total_profit": float(df["profit"].sum()),
        "roa": roa,
        "net_profit": float(df["profit"].sum() - cost * df["funded_amnt"].sum()),
        "net_roa": roa - cost,
    }


def choose_hurdle(table: pd.DataFrame, min_approval: float = 0.5) -> float:
    """Max realized NET profit, keeping at least `min_approval` of applicants
    (a business would not accept a model that declines almost everyone).
    Ties (e.g. a range of hurdles that all approve 100%) go to the highest
    hurdle with that profit, so the reported h is not just the grid's edge."""
    t = table[table["approval_rate"] >= min_approval]
    if t.empty:
        t = table
    best = t["net_profit"].max()
    return float(t.loc[t["net_profit"] == best, "hurdle"].max())
