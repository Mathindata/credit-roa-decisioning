"""Synthetic data in the exact raw Lending Club format.

Used for tests, CI and for checking the pipeline runs before you download the
real file. The numbers it produces mean nothing about real credit risk.

    python -m creditroa.synthetic --rows 60000 --out data/synthetic_lc.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other",
            "major_purchase", "small_business", "car", "medical"]
STATES = ["CA", "NY", "TX", "FL", "IL", "NJ", "PA", "OH", "GA", "AB_TEST"]
HOME = ["MORTGAGE", "RENT", "OWN"]
VERIF = ["Verified", "Source Verified", "Not Verified"]
EMP = ["< 1 year", "1 year", "2 years", "3 years", "5 years", "8 years", "10+ years", "n/a"]


def make_synthetic(rows: int = 60_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = rows

    issue = pd.to_datetime("2008-01-01") + pd.to_timedelta(rng.integers(0, 365 * 11, n), unit="D")
    term = np.where(rng.random(n) < 0.8, " 36 months", " 60 months")
    fico_low = rng.normal(695, 30, n).clip(660, 845).round() // 5 * 5
    annual_inc = np.exp(rng.normal(11.1, 0.5, n)).round(-2)
    dti = rng.gamma(4, 4.5, n).clip(0, 45).round(2)
    loan_amnt = (rng.gamma(2.2, 6500, n).clip(1000, 40000) // 25 * 25)
    revol_util = rng.beta(2.5, 2.5, n) * 100
    inq = rng.poisson(0.7, n)
    delinq = rng.poisson(0.3, n)
    purpose = rng.choice(PURPOSES, n, p=[.55, .2, .06, .07, .03, .03, .03, .03])
    hist_years = rng.gamma(5, 3.2, n).clip(2, 50)

    # hidden risk score -> default probability (with a mild drift over time)
    year = issue.year.to_numpy()
    z = (-1.9
         - 0.022 * (fico_low - 695)
         + 0.025 * (dti - 18)
         + 0.35 * np.log(loan_amnt / annual_inc * 5)
         + 0.10 * inq + 0.12 * delinq
         + 0.006 * (revol_util - 50)
         + 0.45 * (purpose == "small_business")
         - 0.015 * (hist_years - 16)
         + 0.06 * (year - 2012)
         + rng.normal(0, 0.35, n))
    p = 1 / (1 + np.exp(-z))
    y = rng.random(n) < p

    # LC-style pricing: a noisy version of the same risk
    int_rate = (6 + 55 * p + rng.normal(0, 1.5, n)).clip(5.3, 30.9).round(2)
    grades = np.array(list("ABCDEFG"))
    gi = np.clip(((int_rate - 5) // 4).astype(int), 0, 6)
    sub = np.clip(((int_rate - 5) % 4 // 0.8).astype(int) + 1, 1, 5)
    sub_grade = np.char.add(grades[gi], sub.astype(str))
    months = np.where(term == " 36 months", 36, 60)
    r = int_rate / 1200
    installment = (loan_amnt * r / (1 - (1 + r) ** -months)).round(2)

    # payments: good loans pay interest for part of the term (prepayment),
    # bad loans pay a fraction of the schedule, then some recovery
    full = installment * months
    paid_frac_good = rng.uniform(0.55, 1.0, n)
    good_total = loan_amnt + (full - loan_amnt) * paid_frac_good
    paid_frac_bad = rng.beta(2, 3.5, n)
    recoveries = np.where(y, loan_amnt * rng.uniform(0, 0.12, n), 0.0).round(2)
    bad_total = full * paid_frac_bad * 0.75 + recoveries
    total_pymnt = np.where(y, bad_total, good_total).round(2)

    first_line = issue - pd.to_timedelta((hist_years * 365.25).astype(int), unit="D")
    status = np.where(y, "Charged Off", "Fully Paid")
    # recent long loans are still running
    unfinished = (issue + pd.to_timedelta(months * 30, unit="D")) > pd.Timestamp("2018-12-31")
    status = np.where(unfinished & (rng.random(n) < 0.7), "Current", status)

    # a few credit-report fields: present only from 2012 on, and carrying part of
    # the hidden risk that the basic columns miss (like a real bureau file)
    hidden = z + rng.normal(0, 0.5, n)
    bureau = {
        "acc_open_past_24mths": rng.poisson(np.exp(1.2 + 0.25 * hidden.clip(-3, 3))),
        "bc_util": (100 / (1 + np.exp(-(0.6 * hidden + rng.normal(0, 1, n))))).round(1),
        "mths_since_recent_inq": rng.exponential(np.exp(2 - 0.3 * hidden.clip(-3, 3))).round(),
        "tot_hi_cred_lim": (annual_inc * rng.uniform(1, 4, n)).round(),
        "num_tl_op_past_12m": rng.poisson(np.exp(0.6 + 0.2 * hidden.clip(-3, 3))),
    }
    before = np.asarray(year) < 2012
    for k, v in bureau.items():
        bureau[k] = np.where(before, np.nan, v.astype(float))

    return pd.DataFrame({
        **bureau,
        "id": np.arange(1, n + 1),
        "issue_d": issue.strftime("%b-%Y"),
        "term": term,
        "loan_amnt": loan_amnt, "funded_amnt": loan_amnt,
        "int_rate": int_rate, "installment": installment,
        "grade": grades[gi], "sub_grade": sub_grade,
        "emp_length": rng.choice(EMP, n),
        "home_ownership": rng.choice(HOME, n, p=[.5, .4, .1]),
        "annual_inc": annual_inc,
        "verification_status": rng.choice(VERIF, n),
        "purpose": purpose, "addr_state": rng.choice(STATES, n),
        "dti": dti, "delinq_2yrs": delinq,
        "earliest_cr_line": first_line.strftime("%b-%Y"),
        "fico_range_low": fico_low, "fico_range_high": fico_low + 4,
        "inq_last_6mths": inq, "open_acc": rng.poisson(11, n),
        "pub_rec": rng.poisson(0.2, n),
        "revol_bal": (annual_inc * rng.uniform(0.02, 0.4, n)).round(0),
        "revol_util": revol_util.round(1),
        "total_acc": rng.poisson(24, n), "mort_acc": rng.poisson(1.5, n),
        "pub_rec_bankruptcies": rng.poisson(0.1, n),
        "application_type": np.where(rng.random(n) < 0.97, "Individual", "Joint App"),
        "loan_status": status,
        "total_pymnt": total_pymnt,
        "recoveries": recoveries,
        "collection_recovery_fee": (recoveries * 0.18).round(2),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic_lc.csv")
    a = ap.parse_args()
    df = make_synthetic(a.rows, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} synthetic rows to {a.out}")


if __name__ == "__main__":
    main()
