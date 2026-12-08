"""Load the raw Lending Club file, build the label, the profit columns and the
features, and split the loans by issue date.

Pipeline:  raw csv  ->  load_raw()  ->  prepare()  ->  time_split()
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- loading
def load_raw(path, nrows: int | None = None) -> pd.DataFrame:
    """Read only the columns we need. Works on .csv and .csv.gz."""
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in C.RAW_COLUMNS if c in header]
    missing = set(C.RAW_COLUMNS) - set(usecols)
    if missing:
        print(f"[load_raw] columns not in file (filled with NaN): {sorted(missing)}")
    df = pd.read_csv(path, usecols=usecols, nrows=nrows, low_memory=False)
    for col in missing:
        df[col] = np.nan
    return df


# ---------------------------------------------------------------- parsing helpers
def _to_float_pct(s: pd.Series) -> pd.Series:
    """'13.56%' or 13.56 -> 13.56 (older LC files store rates as strings)."""
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def _term_months(s: pd.Series) -> pd.Series:
    """' 36 months' -> 36"""
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def _emp_length_years(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, 'n/a' -> NaN"""
    s = s.astype(str).str.strip()
    out = s.str.extract(r"(\d+)")[0].astype(float)
    out[s.str.startswith("<")] = 0.0
    return out


def _lc_date(s: pd.Series) -> pd.Series:
    """'Dec-2015' -> Timestamp(2015-12-01). Already-parsed dates pass through."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s.astype(str), format="%b-%Y", errors="coerce")


# ---------------------------------------------------------------- main prep
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Application-time feature engineering. Used both in training and in the API,
    so the model sees the same transformations in both places."""
    out = df.copy()
    out["int_rate"] = _to_float_pct(out["int_rate"])
    out["revol_util"] = _to_float_pct(out["revol_util"])
    out["emp_length_years"] = _emp_length_years(out["emp_length"])
    out["fico"] = (out["fico_range_low"] + out["fico_range_high"]) / 2.0

    inc = out["annual_inc"].clip(lower=1.0)
    out["log_annual_inc"] = np.log(inc)
    out["log_revol_bal"] = np.log1p(out["revol_bal"].clip(lower=0))
    out["loan_to_income"] = out["loan_amnt"] / inc
    out["installment_to_income"] = 12.0 * out["installment"] / inc

    issue = _lc_date(out["issue_d"])
    first_line = _lc_date(out["earliest_cr_line"])
    out["credit_history_years"] = (issue - first_line).dt.days / 365.25

    for col in C.CATEGORICAL_FEATURES + C.LC_PRICING_CATEGORICAL:
        if col not in out:
            out[col] = "missing"
        out[col] = out[col].astype("object").where(out[col].notna(), "missing").astype(str)
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Keep matured 36-month loans with a final status, then build
    label (y), realized profit, and features.

    Why only matured loans?  The file stops at 2018Q4. A 36-month loan issued
    in 2017 has usually not finished. Among such loans, the ones with a final
    status are mostly the early defaults (plus early payoffs), so keeping them
    would make the recent years look far riskier than they are.
    """
    d = df.copy()
    d["term_months"] = _term_months(d["term"])
    d["issue_d"] = _lc_date(d["issue_d"])
    d = d[d["term_months"] == C.TERM_MONTHS]
    last_issue = pd.Timestamp(C.DATA_END) - pd.DateOffset(months=C.TERM_MONTHS)
    d = d[d["issue_d"] <= last_issue]

    status = d["loan_status"].astype(str).str.strip()
    d = d[status.isin(C.GOOD_STATUSES | C.BAD_STATUSES)].copy()
    d["y"] = d["loan_status"].isin(C.BAD_STATUSES).astype(int)  # 1 = default

    # Realized lender profit over the life of the loan (simplified: no servicing
    # fee, no time value of money). total_pymnt already includes recoveries,
    # so we subtract the collection fee paid out of those recoveries.
    d["profit"] = d["total_pymnt"] - d["collection_recovery_fee"].fillna(0) - d["funded_amnt"]
    d["realized_return"] = d["profit"] / d["funded_amnt"]

    d = add_features(d)
    d = d.dropna(subset=["funded_amnt", "total_pymnt", "int_rate", "issue_d"])
    return d.reset_index(drop=True)


def time_split(d: pd.DataFrame):
    """Split by issue date: we always train on the past and test on the future."""
    t1, t2, t3 = (pd.Timestamp(x) for x in (C.TRAIN_END, C.VALID_END, C.TEST_END))
    train = d[d["issue_d"] <= t1]
    valid = d[(d["issue_d"] > t1) & (d["issue_d"] <= t2)]
    test = d[(d["issue_d"] > t2) & (d["issue_d"] <= t3)]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def feature_lists(use_lc_pricing: bool = False):
    num = list(C.NUMERIC_FEATURES)
    cat = list(C.CATEGORICAL_FEATURES)
    if use_lc_pricing:
        num += C.LC_PRICING_NUMERIC
        cat += C.LC_PRICING_CATEGORICAL
    return num, cat
