# Beijing PM2.5 One-Hour-Ahead Forecasting

MSc AI/ML Semester III MLOps laboratory project.

## Objective

Predict PM2.5 concentration one hour ahead using past
and currently available air-quality observations.

## Dataset

UCI Beijing Multi-Site Air Quality; Aotizhongxin station.
Raw data is stored locally in data/raw/ and tracked with DVC
(`data/raw/PRSA_Data_Aotizhongxin_20130301-20170228.csv.dvc`).

## Project structure

- `src/` — Python scripts (data prep, training, packaging, API, monitoring, orchestration)
- `data/` — raw (DVC-tracked) and processed datasets (ignored by Git)
- `models/` — trained model package: `pm25_model.joblib` + `metadata.json`
  (these two small files are committed so CI/Docker can use them)
- `reports/` — generated outputs, metrics, and `practicals_09_to_15_explained.md`
- `monitoring/` — prediction events, delayed labels, drift reports & charts
- `tests/` — pytest API tests (`tests/test_api.py`, 5 tests)
- `Dockerfile`, `.dockerignore`, `requirements-docker.txt` — container build
- `.github/workflows/ci-cd.yml` — GitHub Actions CI/CD (test → build → publish to GHCR)
- `render.yaml` — Render Blueprint for the prebuilt GHCR image

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-mlops.txt   # MLflow, FastAPI, Prefect, DVC, ...
```

## Run the pipeline

```powershell
python src/assess_data_quality.py   # P03: clean raw data
python src/prepare_features.py      # P04: lags/hour/target + chronological splits
python src/train_model.py           # P05: Ridge pipeline + metrics
python src/package_model.py         # P09: package model + metadata + MLflow run
python src/predict_with_package.py  # P09: inference only (no retraining)
python src/verify_model.py          # P09: repeat-prediction check
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000   # P10 API (/docs)
python -m pytest -q                 # P12 tests
python src/send_monitoring_batch.py # P14 batch (API must be running)
python src/monitor_model.py         # P14 drift report (monitoring/reports/)
python src/orchestrate_mlops.py     # P15 full Prefect workflow
```

Docker (P11/P13): `docker build -t beijing-pm25-api:1.0 .` then
`docker run -d --name beijing-pm25-api-container -p 127.0.0.1:8000:8000 -e PORT=8000 beijing-pm25-api:1.0`
(the image now defaults to `${PORT:-10000}` for Render).

Deployment (P13): GitHub Actions publishes
`ghcr.io/kumarwasim/beijing-pm25-api:<commit-tag>` and `:latest` to GHCR;
deploy that prebuilt image on Render with health check path `/health`
(see `render.yaml` and `reports/practicals_09_to_15_explained.md`).

## Progress

- Practicals 01–05: exploration, data quality, feature preparation, Ridge model.
- Practical 06: Git version control. Practical 07: DVC dataset tracking.
- Practical 08: MLflow experiment tracking (`mlflow.db`, run `Ridge_baseline_alpha_1`).
- Practical 09: model packaging (`models/pm25_model.joblib` + `metadata.json`,
  MLflow run `Final_Ridge_Model_Package`, repeat predictions verified).
- Practical 10: FastAPI API (`/`, `/health`, `/predict` with 422 validation).
- Practical 11: Docker image (`beijing-pm25-api:1.0`) — see explained notes for
  the local Docker Desktop steps on a workstation with WSL 2.
- Practical 12: GitHub Actions CI/CD — 5 pytest tests, Docker build, GHCR publish
  on push to `main` only (PRs never publish).
- Practical 13: Render deployment config (`${PORT}` CMD + `render.yaml`,
  health check `/health`) — dashboard steps in the explained notes.
- Practical 14: prediction-event logging, PSI/KS drift vs training reference,
  delayed-label MAE/RMSE (`monitoring/reports/`).
- Practical 15: Prefect orchestration (`src/orchestrate_mlops.py`) coordinating
  file/DVC checks, validation, packaging, verification, tests and summary.

Only describe work as completed if it has actually been run and verified on
your computer — per-practical commands and outputs are documented in
`reports/practicals_09_to_15_explained.md`.

## Reproducibility

Git records code and documentation history. DVC tracks the raw dataset
(`dvc pull` restores it from the configured remote). MLflow records model
experiments and the final package run. `models/metadata.json` fingerprints
the exact training/test CSVs (SHA-256) and library versions used, and
`requirements-mlops.txt` / `requirements-docker.txt` pin the environments.
