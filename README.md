# Credit ROA decisioning

**Approve or decline a consumer loan by its expected return per dollar lent, not just its default score.**

[![ci](https://github.com/Mathindata/credit-roa-decisioning/actions/workflows/ci.yml/badge.svg)](https://github.com/Mathindata/credit-roa-decisioning/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20to%203.13-blue)
![xgboost](https://img.shields.io/badge/model-XGBoost%20%2B%20GLM-orange)
![fastapi](https://img.shields.io/badge/serving-FastAPI%20%2B%20Docker-teal)

Built on 620,000 Lending Club loans (36-month terms, 2007 to 2015), tested on a year the model
never saw, and served as a FastAPI service in Docker with a reason for every decision.

| | |
|---|---|
| **Net profit on 2015 loans** | $25.6M for the served model vs $12.8M approving everyone (**2x**) |
| **Loans declined** | 14.8%, the ones whose expected return was below the cost of funds |
| **Default probability** | AUC 0.685, calibration error 0.011 on the test year |
| **Biggest single gain** | a calibration check showed the model lacked credit-report data; adding it took net profit from $16.0M to $27.8M |

![Net profit by model](docs/figures/net_profit_by_model.png)

## How it works

```mermaid
flowchart LR
    A[Loan application<br/>+ credit report] --> B[Features known<br/>on application day]
    B --> C[P default<br/>XGBoost or GLM]
    C --> D[Calibrate p<br/>isotonic, later year]
    D --> E["E[r] = (1-p)·r_good + p·r_bad"]
    E --> F["Calibrate E[r]<br/>isotonic, later year"]
    F --> G{"E[r] ≥ cost of funds?"}
    G -->|yes| H[Approve]
    G -->|no| I[Decline]
    C -.-> J[Top 3 reasons<br/>TreeSHAP]
    J -.-> H
    J -.-> I
```

1. **Only information known on the application day.** About 55 fields: the application
   (income, DTI, FICO, purpose, ...) and the credit report pulled at application (recent
   accounts, card usage, inquiries, limits). Payment history after the loan starts is never a
   feature. Tests enforce this.
2. **Split by time.** Fit on 2013, calibrate and choose the decision threshold on 2014, report
   once on 2015. Real use is always "learn from the past, decide about the future".
3. **Probability of default** from XGBoost (with monotone constraints, so for example higher
   DTI can never lower predicted risk) and from logistic regression as a baseline.
4. **Expected return per dollar lent.** A repaid loan earns about r_good, which grows with
   the interest rate; a defaulted loan loses about r_bad. E[r] = (1 - p) r_good + p r_bad.
5. **The decision.** Money is not free: at 4% a year, a 36-month loan costs about 0.06 per
   dollar lent. A loan adds value exactly when E[r] > 0.06.
6. **Reasons.** Exact Shapley values split each applicant's score into one contribution per
   feature. The API returns the 3 that raised the risk most, because a lender has to tell a
   declined applicant why.

The math behind each step, from first principles: [docs/walkthrough.md](docs/walkthrough.md).

## Results

All numbers are on the 2015 test year (283,026 loans), from what the loans actually paid back.
Calibration and the threshold were chosen on 2014 (162,570 loans).

| XGBoost inputs | trained on | AUC | approves | net ROA | net profit |
|---|---|---|---|---|---|
| (approve every loan) | | | 100% | 0.35% | $12.8M |
| basic application fields | 2007 to 2013 | 0.665 | 93.4% | 0.47% | $16.0M |
| basic application fields | 2013 only | 0.665 | 90.8% | 0.48% | $16.0M |
| basic + LC grade and rate | 2007 to 2013 | 0.686 | 87.5% | 0.60% | $19.4M |
| basic + credit report | 2013 only | 0.686 | 82.9% | 0.91% | $27.8M |
| **basic + credit report, monotone (served)** | **2013 only** | **0.685** | **85.2%** | **0.82%** | **$25.6M** |
| basic + credit report + LC grade | 2013 only | 0.698 | 75.3% | 1.16% | $32.2M |

Net ROA = (realized profit minus cost of funds) / amount lent. The GLM is close behind in
every row (AUC 0.683 with the credit report). The full report of the served model, with
calibration tables and plots, is in [reports/report.md](reports/report.md).

### What the results say

1. **Small declines, large effect.** Margins are thin: a 6.35% gross return minus a 6%
   funding cost. Declining the 15% to 17% of loans with the lowest expected return about
   doubles net profit.

2. **A calibration check found missing information.** If expected returns were right, the
   best hurdle would equal the funding cost, 0.06. With basic fields only, the best hurdle
   on 2014 was 0.0275. Checking realized against predicted return showed why:
   * realized = 0.045 + 0.47 * E[r] on 2014 (perfect would be 0 + 1 * E[r]): predictions were
     too spread out. In the lowest tenth of E[r] (mean 0.028), loans actually returned 0.061,
     right at the funding cost, which is where the hurdle landed.
   * Among the 20% of loans the model liked least, the gap (realized minus predicted) depended
     on Lending Club's grade: +0.025 for A, +0.031 for B, +0.017 for C, about 0 for D, -0.016
     for E. When LC's grade disagreed with the model, LC was usually right.

   ![Return calibration](docs/figures/return_calibration.png)
   ![Gap by LC grade](docs/figures/gap_by_lc_grade.png)

3. **The credit report supplies most of it.** Adding 34 application-time credit-report
   fields (recent accounts, card usage, recent inquiries, credit limits) raises AUC from 0.665
   to 0.686, the same as copying LC's grade, and net profit from $16.0M to $27.8M. The fields
   start in mid-2012, so this model trains on 2013 only. A control run with basic fields on
   2013 only stays at $16.0M, so the gain comes from the new fields, not the shorter window.
   LC's grade still adds a little on top (AUC 0.698), information beyond this file.
   The return check agrees: with the credit report the 2014 slope rises from 0.47 to 0.65,
   and the gap for loans LC graded A or B shrinks from about +0.03 to about +0.02.

4. **Rescaling does not change decisions; information does.** Calibrating E[r] with a monotone
   map makes the hurdle equal the funding cost and makes expected profit a real dollar
   estimate, but it keeps the order of loans, so it approves the same ones. Better decisions
   came from better inputs.

5. **Default rates drift.** 2015 loans did worse than 2014 loans: average predicted default
   0.135 vs actual 0.149, and after calibrating on 2014, realized returns in 2015 averaged
   0.016 below prediction. Calibration must be refreshed as new outcomes arrive, which is why
   the served model is refit with the newest year (`--deploy-refit`) and `/stats` tracks live
   approval rate and mean predicted risk.

6. **Monotone constraints cost a little.** Forcing risk to move in the expected direction for
   18 features (higher DTI never lowers risk, higher FICO never raises it, and so on) leaves
   AUC almost unchanged (0.685 vs 0.686) but lowers net profit from $27.8M to $25.6M, partly
   through a different hurdle (approving 85.2% instead of 82.9%). The served model keeps the
   constraints: a lender has to explain every decline, and a model that can reward an applicant
   for looking worse on one feature is hard to defend. The $2.2M is the stated price of that.

The served model is XGBoost with the credit report and monotone constraints, **without**
LC's grade and rate: an underwriting model of its own, rather than one leaning on another
lender's risk score. Its main drivers (mean absolute contribution to the log-odds) are FICO,
income, DTI, loan-to-income and accounts opened in the last 24 months, all pointing in the
direction a credit analyst would expect.

![What drives the served model](docs/figures/drivers.png)

The figures are drawn by `docs/figures/make_figures.py` from the numbers in the training
reports, so they can be redrawn without the data file.

## Run it

### 1. Set up (Windows PowerShell)

**a. Check your Python version.** Python 3.11, 3.12 or 3.13 works (pandas 3 needs 3.11 or newer).

```powershell
py -0
```

This lists the installed versions, for example `-V:3.13`. Use one of them in the next step.
If none is 3.11 or newer, install one with `winget install Python.Python.3.13` and open a new
PowerShell window.

**b. Create and activate a virtual environment** from the repo folder (the one with this README):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

If activation fails with "running scripts is disabled", allow your own scripts once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt now starts with `(.venv)`, and `python --version` shows the version you chose.

**c. Install and test:**

```powershell
pip install -r requirements.txt
pip install -e ".[dev,train]"
pytest -q
```

The last line should say `21 passed`. A warning about `httpx` from the test client is harmless.

### 2. Get the data

The Kaggle dataset `wordsforthewise/lending-club` (1.26 GB download) needs a free Kaggle account.

**a. Create an API token.** On kaggle.com: profile picture, **Settings**, **API Tokens**,
**Generate New Token**. Copy the key right away, since it is shown only once. Keep it private:
never put it in a file you commit.

**b. Give the key to the Kaggle tool** for this PowerShell window:

```powershell
$env:KAGGLE_API_TOKEN = "paste-your-key-here"
kaggle --version
```

The version must be 1.8.0 or newer, because new-style tokens need it. If `kaggle` fails with
`No module named 'six'`, run `pip install -U kaggle six`.

**c. Download.** Files from a downloaded zip are marked "from the internet", so Windows blocks
the script until you unblock it:

```powershell
Unblock-File .\scripts\download_data.ps1
.\scripts\download_data.ps1
```

You should end with `data\accepted_2007_to_2018Q4.csv.gz` (about 390 MB). The zip and the
unpacked folders can be deleted afterwards.

**Without the API:** download the dataset from its Kaggle page in the browser, unzip it, and
put only `accepted_2007_to_2018Q4.csv.gz` (still compressed) in the `data` folder.

### 3. Train

The served model (credit report, monotone constraints, refit for deployment):

```powershell
python -m creditroa.train --data data\accepted_2007_to_2018Q4.csv.gz --bureau --monotone --deploy-refit
```

The first run reads the big file (about 2 minutes on a 4-core laptop, a few GB of RAM) and
caches the cleaned loans in `data\`, so later runs start in seconds.

What it does, in order:

1. Fit GLM and XGBoost on the training years (from 2013 with `--bureau`, because the
   credit-report fields start in mid-2012; the script prints their coverage by year).
2. Calibrate p and E[r] on 2014 and choose the hurdle there.
3. Report everything once on 2015.
4. With `--deploy-refit`: refit the chosen model on 2013 to 2014 and calibrate it on 2015, the
   newest outcomes, for serving. The report's numbers stay those of the evaluation in steps 1 to 3.

Outputs:

* `models/model.joblib`, `models/metadata.json`: the served model, profit model, calibrators and hurdle
* `reports/report.md`: all metrics, return calibration, drivers of the model
* `reports/reliability.png`, `reports/return_reliability.png`, `reports/roa_frontier.png`, `reports/policy_table_*.csv`

Options:

* `--bureau`: add the application-time credit-report fields
* `--monotone`: XGBoost monotone constraints, e.g. predicted risk can only rise with DTI and
  only fall with FICO (directions in `config.MONOTONE`)
* `--deploy-refit`: roll the window forward for the served model
* `--use-lc-pricing`: add LC's grade and rate as features
* `--train-start 2013-01-01`: first issue date used for training
* `--models-dir models_x --reports-dir reports_x`: keep a comparison run from overwriting the main one
* `--cost-of-funds 0.05`: yearly funding cost (default 0.04)
* `--min-approval 0.6`: never approve fewer than this share of applicants
* `--synthetic 60000`: run on fake data, no download needed

### 4. Serve locally

```powershell
uvicorn creditroa.api:app --reload
```

Open http://localhost:8000/docs and try `POST /score`. Example body, including the
credit-report fields: `scripts/example_request.json`.

| endpoint | what it does |
|---|---|
| `GET /health` | is the service up, is a model loaded |
| `GET /model-info` | model name, training data, split, hurdle, backtest numbers |
| `POST /score` | one application -> decision, top 3 reasons, p_default, expected return and profit, LTV |
| `POST /score/batch` | up to 1000 applications |
| `GET /stats` | live approval rate and mean p since start (simple drift monitor) |

Example answer:

```json
{"decision": "approve",
 "reasons": [{"feature": "inq_last_6mths", "description": "recent credit inquiries", "contribution": 0.03}, "..."],
 "p_default": 0.113, "expected_return": 0.075, "expected_profit": 895.15, "customer_ltv": 1176.70,
 "hurdle": 0.0675, "model": "xgb", "latency_ms": 12.4}
```

The API checks its input: dates must look like `Aug-2008`, `fico_range_high` cannot be below
`fico_range_low`, unknown credit-report fields are refused, and a model trained with the credit
report refuses requests without its core fields (listed in `config.BUREAU_REQUIRED`), since a
blank there would look like an old loan to the model. The default request in `/docs` is a
complete, valid example.

`reasons` are the features that pushed this applicant's predicted risk up the most, measured
as their contribution to the log-odds of default. A lender must tell a declined applicant why;
these are the starting point for that notice.

### 5. Docker

Install Docker Desktop, train first (the image copies `models/`), then:

```powershell
docker build -t credit-roa .
docker run -p 8000:8000 credit-roa
```

The image installs only what serving needs (`xgboost-cpu` instead of the full GPU build)
and runs as a non-root user.

### 6. Deploy for free on Hugging Face Spaces

1. Create a Space at huggingface.co/new-space, SDK **Docker**, hardware **CPU basic (free)**.
2. Clone it, copy this repo's files into it, and replace its README with `deploy/hf_space_README.md`
   (the header tells Hugging Face to use the Dockerfile on port 8000).
3. The model files are git-ignored in this repo, so add them by force in the Space:
   ```powershell
   git add -f models/model.joblib models/metadata.json
   git add .
   git commit -m "Deploy credit ROA API"
   git push
   ```
4. The Space builds the image and gives you a public URL. `/docs` works there too.
   Free Spaces sleep when idle and wake on the next request.

Render.com (free web service, "Docker" runtime) works the same way.

CI (`.github/workflows/ci.yml`) runs the tests, trains a synthetic model, builds the image,
starts the container and sends a real request, on every push.

## Limits, stated plainly

* Lending Club only shows loans it approved, so the backtest can judge declining some of
  those, not approving people LC declined (reject inference).
* Profit ignores the servicing fee and the time value of money.
* No repeat-customer data, so LTV uses an assumed repeat probability.
* 36-month loans only, so that every loan in the data has finished.

## Next steps

* PySpark version of the feature step, for the full 2.2M rows at scale
* A loss model for defaulted loans (how much is lost depends on rate, amount and timing),
  instead of one average loss for every default
* Score drift monitor comparing live inputs with the training distribution (PSI)
* Profit-weighted training, so the model focuses on loans where errors cost the most
