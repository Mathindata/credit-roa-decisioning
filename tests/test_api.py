import pytest
from fastapi.testclient import TestClient

import creditroa.api as api

STRONG = {"loan_amnt": 8000, "int_rate": 9.5, "annual_inc": 120000, "dti": 6,
          "fico_range_low": 790, "emp_length": "10+ years", "home_ownership": "MORTGAGE",
          "purpose": "credit_card", "earliest_cr_line": "Jan-1995", "issue_d": "Jun-2015",
          "inq_last_6mths": 0, "revol_util": 15}
WEAK = {"loan_amnt": 35000, "int_rate": 9.5, "annual_inc": 30000, "dti": 40,
        "fico_range_low": 660, "emp_length": "< 1 year", "home_ownership": "RENT",
        "purpose": "small_business", "earliest_cr_line": "Jan-2012", "issue_d": "Jun-2015",
        "inq_last_6mths": 5, "delinq_2yrs": 3, "revol_util": 95}


@pytest.fixture(scope="module")
def client(trained_dirs):
    models, _, _ = trained_dirs
    api.MODEL_DIR = models
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_score_shape_and_ranges(client):
    r = client.post("/score", json=STRONG)
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["p_default"] < 1
    assert body["decision"] in {"approve", "decline"}


def test_weak_applicant_riskier_than_strong(client):
    s = client.post("/score", json=STRONG).json()
    w = client.post("/score", json=WEAK).json()
    assert w["p_default"] > s["p_default"]
    assert w["expected_return"] < s["expected_return"]


def test_batch_and_stats(client):
    r = client.post("/score/batch", json=[STRONG, WEAK])
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.get("/stats").json()["n_scored"] >= 2


def test_validation_rejects_bad_input(client):
    bad = dict(STRONG, fico_range_low=200)
    assert client.post("/score", json=bad).status_code == 422
    assert client.post("/score", json=dict(STRONG, term=60)).status_code == 422


def test_reasons_point_at_risky_features(client):
    w = client.post("/score", json=WEAK).json()
    assert 1 <= len(w["reasons"]) <= 3
    assert all(r["contribution"] > 0 for r in w["reasons"])


def test_rejects_inconsistent_or_unknown_input(client):
    assert client.post("/score", json=dict(STRONG, fico_range_high=300)).status_code == 422
    assert client.post("/score", json=dict(STRONG, issue_d="string")).status_code == 422
    assert client.post("/score", json=dict(STRONG, bureau={"additionalProp1": 0})).status_code == 422
    assert client.post("/score", json=dict(STRONG, earliest_cr_line="Jan-2020")).status_code == 422


def test_docs_example_is_valid(client):
    from creditroa.api import EXAMPLE
    assert client.post("/score", json=EXAMPLE).status_code == 200
