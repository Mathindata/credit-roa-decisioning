# Credit ROA decisioning

Approve or decline a consumer loan by its **expected return per dollar lent**, not just its
default score. Built on Lending Club loans (2007 to 2015, 36-month terms) and served as a
FastAPI service in Docker.

```
application ──> features ──> P(default) ──> calibrated P ──> E[return] ──> approve / decline
                (known at     GLM or         isotonic, fit     (1-p)·r_good       E[r] >= hurdle
                 apply time)  XGBoost        on a later year   + p·r_bad
```

What it shows:

* **Leakage-safe features.** Only columns known on the application day. Tests enforce it.
* **Time-based split.** Train 2007 to 2013, calibrate and tune on 2014, test once on 2015.
* **GLM vs gradient boosting** for probability of default.
* **Probabilistic calibration** (isotonic), with AUC, Brier, log loss, ECE and reliability plots.
* **A decision layer.** Expected return from p and the loan rate, a hurdle chosen to maximize
  profit, and a backtest of ROA and total profit vs approval rate on realized loan outcomes.
* **LTV structure.** First-loan value plus discounted repeat loans, under stated assumptions.
* **Serving.** FastAPI with input validation, batch scoring, a small live monitor, Docker, CI.

The math and the reasons behind each choice are in [docs/walkthrough.md](docs/walkthrough.md).

## Results

Filled in by `reports/report.md` after training on the real data.

## Run it

### 1. Set up (Windows PowerShell)

Python 3.12 is recommended (pandas 3 needs 3.11 or newer).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e ".[dev,train]"
pytest -q                      # 15 tests, trains a small synthetic model, ~10 s
```

### 2. Get the data

Kaggle dataset `wordsforthewise/lending-club` (about 1.6 GB, free account needed).
Put your Kaggle API token in `C:\Users\<you>\.kaggle\kaggle.json`, then:

```powershell
.\scripts\download_data.ps1
```

### 3. Train

```powershell
python -m creditroa.train --data data\accepted_2007_to_2018Q4.csv.gz
```

The first run reads the big file (a few minutes, a few GB of RAM) and caches the cleaned loans
as `data\prepared_accepted_2007_to_2018Q4.parquet`, so later runs start in seconds.
Outputs:

* `models/model.joblib`, `models/metadata.json`: the served model, profit model and hurdle
* `reports/report.md`, `reports/reliability.png`, `reports/roa_frontier.png`, `reports/policy_table_*.csv`

Options: `--use-lc-pricing` (add LC's grade and rate as features),
`--min-approval 0.6`, `--synthetic 60000` (no download).

### 4. Serve locally

```powershell
uvicorn creditroa.api:app --reload
```

Open http://localhost:8000/docs and try `POST /score`. Example body: `scripts/example_request.json`.

| endpoint | what it does |
|---|---|
| `GET /health` | is the service up, is a model loaded |
| `GET /model-info` | model name, training data, split, hurdle, backtest numbers |
| `POST /score` | one application -> decision, p_default, expected return and profit, LTV |
| `POST /score/batch` | up to 1000 applications |
| `GET /stats` | live approval rate and mean p since start (simple drift monitor) |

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
* Monotone constraints in XGBoost (e.g. risk never falls as DTI rises)
* Score drift monitor comparing live inputs with the training distribution (PSI)
* Profit-weighted training, so the model focuses on loans where errors cost the most
