"""Central configuration: which columns we read, which we may use as features,
and how we split the data in time.

The most important idea in this file is the split between
APPLICATION-TIME columns (known when the person applies, allowed as features)
and OUTCOME columns (only known months or years later, never allowed as features).
Mixing them up is called leakage, and it makes a model look great offline
and fail in production.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Raw Lending Club columns we read (everything else in the 151-column file is skipped).
RAW_COLUMNS = [
    # identifiers and timing
    "id", "issue_d", "term",
    # application-time borrower and loan info
    "loan_amnt", "funded_amnt", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "application_type",
    # OUTCOME columns: used for the label and for profit, never as features
    "loan_status", "total_pymnt", "recoveries", "collection_recovery_fee",
]

# Final statuses only. "Current" or "Late" loans have no known outcome yet.
GOOD_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}
BAD_STATUSES = {
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
}

# Engineered numeric features (built in data.py).
NUMERIC_FEATURES = [
    "loan_amnt", "log_annual_inc", "dti", "fico", "emp_length_years",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "log_revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "credit_history_years", "loan_to_income",
]
CATEGORICAL_FEATURES = [
    "home_ownership", "verification_status", "purpose", "addr_state",
    "application_type",
]

# Lending Club's own pricing. grade, sub_grade and int_rate are the output of
# LC's internal risk model, and installment is computed from int_rate.
# By default we do NOT feed them to our model: we want our own underwriting
# model, not a copy of theirs. int_rate is still used in the profit formula,
# because the price of the loan is given and our job is approve or decline.
LC_PRICING_NUMERIC = ["int_rate", "installment_to_income"]
LC_PRICING_CATEGORICAL = ["sub_grade"]

# Time split for 36-month loans (see data.py for why only matured loans are kept).
# train: issued up to and including TRAIN_END
# valid: issued in (TRAIN_END, VALID_END]  -> used for calibration and threshold choice
# test:  issued in (VALID_END, TEST_END]   -> touched once, for the final numbers
TRAIN_END = "2013-12-31"
VALID_END = "2014-12-31"
TEST_END = "2015-12-31"

# The Kaggle file covers loans issued up to 2018Q4, so a 36-month loan has
# a known outcome only if it was issued 36 months before that.
DATA_END = "2018-12-31"
TERM_MONTHS = 36

RANDOM_STATE = 42
