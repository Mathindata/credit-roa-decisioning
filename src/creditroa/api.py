"""FastAPI service: one loan application in, a decision out.

Run locally:   uvicorn creditroa.api:app --reload
Docs:          http://localhost:8000/docs   (interactive, try requests there)
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import config as C
from .config import REASON_LABELS
from .data import add_features
from .decision import customer_ltv

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[2] / "models"))
STATE: dict = {}
MON_YYYY = r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-(19|20)\d{2}$"
ALLOWED_BUREAU = set(C.BUREAU_COUNT_COLUMNS + C.BUREAU_MONEY_COLUMNS)

# Shown by "Try it out" in /docs, so the default request is a valid, complete one.
EXAMPLE = {
    "loan_amnt": 12000, "int_rate": 13.5, "annual_inc": 65000, "dti": 18.2,
    "fico_range_low": 700, "emp_length": "5 years", "home_ownership": "RENT",
    "verification_status": "Verified", "purpose": "credit_card", "addr_state": "CA",
    "earliest_cr_line": "Aug-2008", "inq_last_6mths": 1, "open_acc": 11,
    "revol_bal": 14000, "revol_util": 45.0, "total_acc": 24, "mort_acc": 0,
    "repeat_prob": 0.3,
    "bureau": {
        "acc_open_past_24mths": 4, "num_tl_op_past_12m": 2, "mo_sin_rcnt_tl": 6,
        "num_actv_rev_tl": 5, "num_rev_tl_bal_gt_0": 5, "tot_cur_bal": 45000,
        "tot_hi_cred_lim": 80000, "total_rev_hi_lim": 30000, "bc_util": 52.0,
        "percent_bc_gt_75": 25.0, "mths_since_recent_inq": 5, "mths_since_recent_bc": 9,
        "mo_sin_old_rev_tl_op": 150, "mo_sin_rcnt_rev_tl_op": 8, "num_actv_bc_tl": 3,
        "num_bc_tl": 6, "num_il_tl": 7, "num_op_rev_tl": 8, "num_accts_ever_120_pd": 0,
        "pct_tl_nvr_dlq": 100.0, "avg_cur_bal": 5200, "bc_open_to_buy": 9000,
        "tot_coll_amt": 0, "total_bal_ex_mort": 45000, "total_bc_limit": 20000,
        "total_il_high_credit_limit": 35000, "collections_12_mths_ex_med": 0,
        "acc_now_delinq": 0, "chargeoff_within_12_mths": 0, "tax_liens": 0, "delinq_amnt": 0,
    },
}


class LoanApplication(BaseModel):
    """Fields known at application time, in Lending Club's raw format."""
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE]})
    loan_amnt: float = Field(..., gt=0, examples=[12000])
    int_rate: float = Field(..., gt=0, lt=40, description="annual rate in percent", examples=[13.5])
    term: Literal[36] = 36
    annual_inc: float = Field(..., gt=0, examples=[65000])
    dti: float = Field(..., ge=0, examples=[18.2])
    fico_range_low: float = Field(..., ge=300, le=850, examples=[700])
    fico_range_high: float | None = Field(None, ge=300, le=850,
                                          description="defaults to fico_range_low + 4")
    emp_length: str = Field("n/a", examples=["5 years"])
    home_ownership: str = Field("RENT", examples=["RENT"])
    verification_status: str = Field("Not Verified", examples=["Verified"])
    purpose: str = Field("debt_consolidation", examples=["credit_card"])
    addr_state: str = Field("CA", examples=["CA"])
    application_type: str = "Individual"
    sub_grade: str | None = Field(None, description="only used by a model trained with --use-lc-pricing")
    earliest_cr_line: str = Field(..., pattern=MON_YYYY, description="Mon-YYYY, e.g. Aug-2008")
    issue_d: str | None = Field(None, pattern=MON_YYYY, description="Mon-YYYY, defaults to this month")
    delinq_2yrs: float = 0
    inq_last_6mths: float = 0
    open_acc: float = 10
    pub_rec: float = 0
    revol_bal: float = 10000
    revol_util: float | None = 50.0
    total_acc: float = 20
    mort_acc: float | None = 0
    pub_rec_bankruptcies: float | None = 0
    bureau: dict[str, float | None] | None = Field(
        None, description="credit-report fields, only used by a model trained with --bureau")
    repeat_prob: float = Field(0.0, ge=0, le=1,
                               description="assumed chance a repaying customer borrows again (LTV)")


    @field_validator("bureau")
    @classmethod
    def _known_bureau_fields(cls, v):
        if v:
            unknown = sorted(set(v) - ALLOWED_BUREAU)
            if unknown:
                raise ValueError(f"unknown credit-report fields: {unknown}. "
                                 f"Allowed: {sorted(ALLOWED_BUREAU)}")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        if self.fico_range_high is not None and self.fico_range_high < self.fico_range_low:
            raise ValueError("fico_range_high must be >= fico_range_low")
        first = pd.to_datetime(self.earliest_cr_line, format="%b-%Y")
        issue = pd.to_datetime(self.issue_d, format="%b-%Y") if self.issue_d else pd.Timestamp.today()
        if first > issue:
            raise ValueError("earliest_cr_line must be before the application date")
        return self


class Reason(BaseModel):
    feature: str
    description: str
    contribution: float = Field(description="push on the log-odds of default")


class Decision(BaseModel):
    decision: Literal["approve", "decline"]
    reasons: list[Reason] = Field(description="top factors that raised predicted risk")
    p_default: float
    expected_return: float
    expected_profit: float
    customer_ltv: float
    hurdle: float
    model: str
    latency_ms: float


def _load():
    bundle = joblib.load(MODEL_DIR / "model.joblib")
    STATE.update(bundle)
    STATE["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    STATE["stats"] = {"n": 0, "n_approved": 0, "sum_p": 0.0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        _load()
    except FileNotFoundError:
        print(f"[api] no model in {MODEL_DIR}; train one first (python -m creditroa.train ...)")
    yield


app = FastAPI(title="Credit ROA decisioning", version="0.1.0", lifespan=lifespan)


def _to_frame(apps: list[LoanApplication]) -> pd.DataFrame:
    rows = []
    for a in apps:
        r = a.model_dump()
        r.update(r.pop("bureau") or {})
        r["fico_range_high"] = r["fico_range_high"] or r["fico_range_low"] + 4
        r["issue_d"] = r["issue_d"] or date.today().strftime("%b-%Y")
        rate = r["int_rate"] / 1200
        r["installment"] = r["loan_amnt"] * rate / (1 - (1 + rate) ** -r["term"])
        rows.append(r)
    return add_features(pd.DataFrame(rows))


def _score(apps: list[LoanApplication]) -> list[Decision]:
    if "scorer" not in STATE:
        raise HTTPException(503, "model not loaded")
    t = time.perf_counter()
    if any(f.startswith("log_tot_hi_cred_lim") for f in STATE["scorer"].num):
        for i, a in enumerate(apps):
            missing = [f for f in C.BUREAU_REQUIRED if (a.bureau or {}).get(f) is None]
            if missing:
                raise HTTPException(422, f"application {i}: this model needs credit-report "
                                         f"fields in 'bureau', missing: {missing}")
    X = _to_frame(apps)
    p = STATE["scorer"].predict(X)
    er = STATE["profit_model"].expected_return(p, X["int_rate"])
    if STATE.get("return_calibrator") is not None:
        er = STATE["return_calibrator"].transform(er)
    profit = X["loan_amnt"].to_numpy() * er
    ltv = customer_ltv(profit, p, X["repeat_prob"].to_numpy())
    h = STATE["hurdle"]
    reasons = STATE["scorer"].reasons(X, top=3)
    ms = (time.perf_counter() - t) * 1000 / len(apps)
    out = []
    for i in range(len(apps)):
        ok = bool(er[i] >= h)
        out.append(Decision(decision="approve" if ok else "decline",
                            reasons=[Reason(feature=f,
                                            description=REASON_LABELS.get(f, f)
                                            + (" (not provided)" if f in X and pd.isna(X[f].iloc[i]) else ""),
                                            contribution=round(v, 4)) for f, v in reasons[i]],
                            p_default=round(float(p[i]), 5),
                            expected_return=round(float(er[i]), 5),
                            expected_profit=round(float(profit[i]), 2),
                            customer_ltv=round(float(ltv[i]), 2),
                            hurdle=h, model=STATE["meta"]["model_name"],
                            latency_ms=round(ms, 2)))
        s = STATE["stats"]
        s["n"] += 1
        s["n_approved"] += ok
        s["sum_p"] += float(p[i])
    return out


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "scorer" in STATE}


@app.get("/model-info")
def model_info():
    if "meta" not in STATE:
        raise HTTPException(503, "model not loaded")
    m = STATE["meta"]
    keys = ["model_name", "trained_at", "data_source", "synthetic", "use_lc_pricing",
            "split", "profit_model", "hurdle", "decisions_test", "approve_all_test"]
    return {k: m[k] for k in keys}


@app.get("/stats")
def stats():
    """Tiny live monitor: if approval rate or mean p drifts far from the
    backtest, the incoming population has changed and the model needs a look."""
    s = STATE.get("stats", {"n": 0})
    if not s["n"]:
        return {"n_scored": 0}
    return {"n_scored": s["n"], "approval_rate": s["n_approved"] / s["n"],
            "mean_p_default": s["sum_p"] / s["n"]}


@app.post("/score", response_model=Decision)
def score(app_in: LoanApplication):
    return _score([app_in])[0]


@app.post("/score/batch", response_model=list[Decision])
def score_batch(apps: list[LoanApplication]):
    if not apps or len(apps) > 1000:
        raise HTTPException(422, "send between 1 and 1000 applications")
    return _score(apps)

