import numpy as np
import pandas as pd

from creditroa import config as C
from creditroa.data import _emp_length_years, feature_lists, prepare, time_split
from creditroa.decision import ProfitModel, customer_ltv, policy_table
from creditroa.metrics import score_all
from creditroa.synthetic import make_synthetic

OUTCOME_COLS = {"loan_status", "total_pymnt", "recoveries", "collection_recovery_fee",
                "y", "profit", "realized_return"}


def test_no_outcome_column_is_a_feature():
    for flag in (False, True):
        num, cat = feature_lists(flag)
        assert not OUTCOME_COLS & set(num + cat)


def test_lc_pricing_excluded_by_default():
    num, cat = feature_lists(False)
    assert "int_rate" not in num and "sub_grade" not in cat


def test_prepare_keeps_only_matured_final_36_month_loans():
    d = prepare(make_synthetic(5000, seed=1))
    assert set(d["term_months"]) == {36}
    assert d["issue_d"].max() <= pd.Timestamp(C.DATA_END) - pd.DateOffset(months=36)
    assert set(d["y"]) <= {0, 1}


def test_time_split_is_ordered_and_disjoint():
    tr, va, te = time_split(prepare(make_synthetic(8000, seed=2)))
    assert tr["issue_d"].max() < va["issue_d"].min()
    assert va["issue_d"].max() < te["issue_d"].min()


def test_emp_length_parsing():
    s = pd.Series(["< 1 year", "1 year", "10+ years", "n/a"])
    out = _emp_length_years(s).tolist()
    assert out[:3] == [0.0, 1.0, 10.0] and np.isnan(out[3])


def test_auc_ignores_scale_but_brier_does_not():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.5, 5000)
    y = (rng.random(5000) < p).astype(int)
    a, b = score_all(y, p), score_all(y, p * 0.5)
    assert abs(a["auc"] - b["auc"]) < 1e-12
    assert b["brier"] > a["brier"]


def test_expected_return_falls_as_default_risk_rises():
    d = prepare(make_synthetic(8000, seed=3))
    pm = ProfitModel().fit(d)
    er = pm.expected_return([0.05, 0.2, 0.5], [13.0, 13.0, 13.0])
    assert er[0] > er[1] > er[2]


def test_higher_hurdle_never_approves_more():
    d = prepare(make_synthetic(8000, seed=4))
    er = np.random.default_rng(0).normal(0.05, 0.1, len(d))
    t = policy_table(d, er)
    assert (np.diff(t["approval_rate"].to_numpy()) <= 0).all()


def test_ltv_reduces_to_first_loan_without_repeats():
    assert customer_ltv(100.0, 0.1, repeat_prob=0.0) == 100.0
    assert customer_ltv(100.0, 0.1, repeat_prob=0.5) > 100.0


def test_training_writes_artifacts(trained_dirs):
    models, reports, meta = trained_dirs
    assert (models / "model.joblib").exists() and (models / "metadata.json").exists()
    assert (reports / "reliability.png").exists() and (reports / "report.md").exists()
    for name in ("glm", "xgb"):
        assert meta["metrics"][name]["test_calibrated"]["auc"] > 0.6
