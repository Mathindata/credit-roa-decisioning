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

# Credit-report ("bureau") fields from the application-time credit pull.
# Lending Club added most of them around 2012, so older loans have them missing.
# Fields that are updated after the loan starts (last_fico_*, last_credit_pull_d,
# anything about hardship or settlement) are NOT in this list.
BUREAU_COUNT_COLUMNS = [
    "acc_open_past_24mths", "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mths_since_recent_bc",
    "mths_since_recent_inq", "mths_since_last_delinq", "mths_since_last_record",
    "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_tl", "num_il_tl", "num_op_rev_tl",
    "num_rev_tl_bal_gt_0", "num_tl_op_past_12m", "num_accts_ever_120_pd",
    "pct_tl_nvr_dlq", "percent_bc_gt_75", "bc_util", "collections_12_mths_ex_med",
    "acc_now_delinq", "chargeoff_within_12_mths", "tax_liens",
]
# dollar amounts: heavy right tails, so the model gets log(1 + x)
BUREAU_MONEY_COLUMNS = [
    "avg_cur_bal", "bc_open_to_buy", "tot_coll_amt", "tot_cur_bal", "tot_hi_cred_lim",
    "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
    "total_rev_hi_lim", "delinq_amnt",
]
# Fields every credit file has from 2013 on. A model trained with --bureau
# refuses requests without them, because a blank here looks like a pre-2013 loan
# to the model, and it would score (and explain) the applicant wrongly.
# Other bureau fields may be blank for a real reason (no bank card, never late).
BUREAU_REQUIRED = [
    "acc_open_past_24mths", "num_tl_op_past_12m", "mo_sin_rcnt_tl", "num_actv_rev_tl",
    "num_rev_tl_bal_gt_0", "tot_cur_bal", "tot_hi_cred_lim", "total_rev_hi_lim",
]
BUREAU_NUMERIC = BUREAU_COUNT_COLUMNS + [f"log_{c}" for c in BUREAU_MONEY_COLUMNS]
RAW_COLUMNS += BUREAU_COUNT_COLUMNS + BUREAU_MONEY_COLUMNS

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

# Cost of the money we lend. A lender borrows (or ties up) capital to fund loans.
# A 36-month amortizing loan of A dollars has, on average, about A/2 outstanding
# for 3 years, so it uses about 1.5 "dollar-years" of capital per dollar lent.
# Funding cost per dollar lent  c = ANNUAL_COST_OF_FUNDS * CAPITAL_YEARS.
ANNUAL_COST_OF_FUNDS = 0.04
CAPITAL_YEARS = 1.5

# Monotone constraints for XGBoost (--monotone): +1 means predicted default risk
# may only go UP (or stay flat) as the feature grows, -1 means only DOWN.
# These are directions any credit analyst would sign off on. They stop the model
# from learning odd wiggles (e.g. risk dropping at very high DTI because of a few
# unusual loans), make reason codes consistent, and are easy to defend to a regulator.
MONOTONE = {
    "dti": +1, "loan_to_income": +1, "inq_last_6mths": +1, "delinq_2yrs": +1,
    "pub_rec": +1, "pub_rec_bankruptcies": +1, "revol_util": +1,
    "fico": -1, "log_annual_inc": -1, "credit_history_years": -1,
    "acc_open_past_24mths": +1, "num_tl_op_past_12m": +1, "bc_util": +1,
    "percent_bc_gt_75": +1, "num_accts_ever_120_pd": +1, "log_tot_coll_amt": +1,
    "mths_since_recent_inq": -1, "pct_tl_nvr_dlq": -1,
}

# Plain-language reasons, used when the API explains a decision.
REASON_LABELS = {
    "fico": "credit score",
    "dti": "debt payments relative to income",
    "loan_to_income": "loan amount relative to income",
    "log_annual_inc": "annual income",
    "inq_last_6mths": "recent credit inquiries",
    "revol_util": "share of revolving credit in use",
    "bc_util": "share of bank card limits in use",
    "percent_bc_gt_75": "share of bank cards over 75% of limit",
    "acc_open_past_24mths": "accounts opened in the last 24 months",
    "num_tl_op_past_12m": "accounts opened in the last 12 months",
    "mths_since_recent_inq": "time since the most recent inquiry",
    "credit_history_years": "length of credit history",
    "delinq_2yrs": "delinquencies in the last 2 years",
    "pub_rec": "public records",
    "pub_rec_bankruptcies": "bankruptcies",
    "emp_length_years": "length of employment",
    "purpose": "loan purpose",
    "home_ownership": "home ownership",
    "verification_status": "income verification",
    "addr_state": "state",
    "loan_amnt": "loan amount",
    "mort_acc": "mortgage accounts",
    "pct_tl_nvr_dlq": "share of accounts never delinquent",
    "num_accts_ever_120_pd": "accounts ever 120+ days past due",
}

RANDOM_STATE = 42
