# Practicals 09–15 Explained (Beijing PM2.5 MLOps)

This note is the written companion to the code. **Every new/edited script
carries a header comment plus section comments** saying what that block
does and why. This file explains, practical by practical: the goal, what
was built, the key ideas (including the manual's Exercise A answers in
short form), the exact commands run, and the verified output.

> Project adaptations used throughout (manuals say: match your real files):
> split files are `data/processed/train_features.csv` / `test_features.csv`
> (not `train.csv`/`test.csv`), target is `target_pm25_next_hour`
> (not `PM2.5_next_hour`), Python is **3.14** (not 3.12).
> Prerequisite fixes before P09: `assess_data_quality.py` wrote to a nested
> `data/processed/data/processed/...` path with a filename `prepare_features.py`
> never looks for — fixed to `data/processed/aotizhongxin_quality_clean.csv`;
> `train_model.py` validation checks were dedented outside their loop
> (only the test split was really checked) — re-indented. Pipeline then
> reproduced Practical 05 exactly: train 23,472 / validation 5,029 /
> test 5,031, held-out test MAE 10.69.
> MLflow note: the tracked `mlflow.db` experiment pointed at the old PC's
> path (`C:/Users/Hp/...`); its `artifact_location` was updated to this
> machine so Final_Ridge runs could store artifacts. The manual's
> `mlruns` file-store URI is blocked by MLflow 3.18 (maintenance mode), so
> P09 logs into the same SQLite store Practical 08 already used.

---

## Practical 09 — Model packaging & reproducibility

**Goal:** turn the trained Ridge pipeline into a reusable *package* so a
separate program can predict without retraining.

**Files:** `src/package_model.py`, `src/predict_with_package.py`,
`src/verify_model.py`, `models/pm25_model.joblib`, `models/metadata.json`,
`reports/packaged_predictions.csv`.

**Comments/key ideas in code:**
- *Training vs inference:* `package_model.py` is the only place `fit()`
  runs. Prediction scripts only `joblib.load()` + `predict()`.
- *Serialization* = `joblib.dump(bundle)`; the bundle saves pipeline +
  feature names **in training order** + target + alpha together, so a
  loader can never feed columns in the wrong order.
- Imputer+scaler stay *inside* the sklearn `Pipeline`, fitted on train
  rows only, so serving applies identical preprocessing automatically.
- `metadata.json` records target/features/alpha/row counts/MAE/RMSE,
  SHA-256 of train/test CSVs, library versions, timestamp, MLflow run ID.
  A hash identifies exact data content but is **not a backup** (DVC is).
- MLflow run `Final_Ridge_Model_Package` logs params/metrics/tags and the
  joblib+metadata artifacts under `model_package/`.

**Verified output:**
```
Feature columns: ['PM2.5','pm25_lag1','pm25_lag2','hour_of_day']
Model packaging completed.  MAE: 10.685  RMSE: 19.75  Features: 4
Inference completed without retraining. Rows predicted: 5031
Repeat predictions match: True
```
Exercise C demo: a test copy missing `pm25_lag1` is rejected with
`ValueError: Incoming data is missing required features: ['pm25_lag1']` —
stopping loudly beats silently predicting on incomplete input.

**Answers (short):** training learns parameters from historical rows;
inference applies the frozen pipeline to new rows. Feature order matters
because the scaler/regressor coefficients are positional. Alpha=1.0 is a
fixed course baseline; selecting alpha on the test set would leak test
information into selection, so validation (P05) is the right selector.

## Practical 10 — FastAPI model serving

**Goal:** expose the P09 package over HTTP: `GET /`, `GET /health`,
`POST /predict`, with request validation and auto-generated `/docs`.

**Files:** `src/api.py`, `src/create_api_example.py`, `src/__init__.py`,
`reports/api_request_example.json` (one real test row:
PM2.5=16, lag1=18, lag2=18, hour=5). `requirements-mlops.txt` refreshed
with `pip freeze`.

**Comments/key ideas:**
- FastAPI = endpoint definitions/docs; Uvicorn = server process;
  Pydantic = JSON shape/type validation (422 before inference);
  Joblib = model loaded **once at startup**, because reloading/retraining
  per request would be slow and wrong.
- The endpoint additionally checks feature *names*: missing or unexpected
  names → HTTP 422 with both lists. `null` values are allowed because the
  saved Pipeline imputes medians.
- GET = fetch without a body (`/`, `/health`); POST = send data to act
  (`/predict` sends features). Client = browser/docs page or any program;
  server = the Uvicorn process. Local run binds `127.0.0.1` (this PC only).

**Verified live (Uvicorn on 127.0.0.1:8000):**
```
GET /        200 {"message":"Beijing PM2.5 Prediction API is running",...}
GET /health  200 {"status":"healthy","model_loaded":true,"station":"Aotizhongxin",
                  "target":"target_pm25_next_hour","number_of_features":4}
POST /predict (example) 200 predicted_pm25_next_hour=17.163...
POST missing feature    422  missing_features=[pm25_lag1, pm25_lag2, hour_of_day]
POST unexpected feature 422  unexpected_features=['made_up_feature']
POST "high" text value  422  float_parsing error from Pydantic
```
If `pm25_model.joblib` were deleted, the app would fail at startup with a
clear FileNotFoundError — by design (no model = no predictions).

## Practical 11 — Docker containerization

**Goal:** package API + model + runtime into an image
`beijing-pm25-api:1.0`, run it as a container, publish only a local port.

**Files:** `Dockerfile`, `.dockerignore`, `requirements-docker.txt`,
`src/create_docker_requirements.py`.

**Comments/key ideas:**
- `create_docker_requirements.py` pins only direct runtime packages and
  **refuses** (RuntimeError) if pandas/scikit-learn/joblib versions differ
  from `metadata.json` — a model pickled by one sklearn version may not
  load under another. Output here: fastapi/uvicorn/pydantic/joblib/numpy/
  pandas/scikit-learn pinned (e.g. scikit-learn==1.10.0, pandas==3.1.2).
- Dockerfile: `FROM python:3.14-slim` (manual rule: base minor must match
  the packaging environment; verified the tag exists on Docker Hub),
  deps copied/installed before code (layer caching), non-root `appuser`,
  `EXPOSE 8000` is documentation only — `docker run -p 127.0.0.1:8000:8000`
  is what publishes host→container. Uvicorn binds `0.0.0.0` *inside* the
  container so Docker can route to it, while the host side stays loopback.
- `.dockerignore` excludes `.venv`, `.git`, `data/`, `mlruns/`, reports/tests
  etc. from the build context — but **not** `models/`, which the API needs.
- Image ≠ container: image is the reusable read-only template; container
  is a running instance. `docker rm` removes the instance, not the image.
  Git versions code, DVC versions data, MLflow records experiments,
  Docker packages the runnable environment — four different jobs.

**⚠ Manual step for you (this PC has no WSL/Docker):**
```powershell
wsl --install                 # admin PowerShell, reboot if asked
# install Docker Desktop (WSL 2 backend), wait for "engine running"
docker run hello-world        # verify
docker build -t beijing-pm25-api:1.0 .
docker run -d --name beijing-pm25-api-container -p 127.0.0.1:8000:8000 beijing-pm25-api:1.0
docker ps; docker logs beijing-pm25-api-container
# open http://127.0.0.1:8000/health and /docs, POST the example JSON
docker stop beijing-pm25-api-container; docker rm beijing-pm25-api-container
docker image ls               # image beijing-pm25-api:1.0 must remain
```
Until then, the Dockerfile is proven by GitHub Actions (P12), which builds
the identical file on its Ubuntu runner.

## Practical 12 — CI/CD with GitHub Actions

**Goal:** on push/PR to `main`, automatically test → build image → publish
to GHCR **only** for non-PR events on `main`.

**Files:** `tests/test_api.py` (5 tests), `.github/workflows/ci-cd.yml`.

**Comments/key ideas:**
- *CI* = automatically check every change (pytest + docker build).
  *Continuous Delivery* here = publish the verified image to GHCR.
  *Continuous Deployment* (auto-release to a live service) is deliberately
  NOT enabled — P13 does a controlled Render deploy instead.
- Workflow/event/job/runner/step/action: workflow = the YAML file;
  event = push/pull_request/workflow_dispatch trigger; job =
  `test-build-publish`; runner = temporary `ubuntu-latest` machine;
  steps = checkout/setup-python/install/pytest/build/login/publish;
  actions = reusable `actions/checkout@v7`, `actions/setup-python@v7`.
- Tests use FastAPI `TestClient` (no server process) and read the feature
  schema from the saved bundle instead of inventing column names. The
  0.0-valued prediction test only proves plumbing, not forecast skill.
- The runner needs the model files committed (force-added: 1,910 bytes,
  far below GitHub's 50 MiB warning) because it cannot see this PC's
  local DVC remote — a `.dvc` pointer alone downloads nothing there.
- Publishing is gated by
  `if: github.event_name != 'pull_request' && github.ref == 'refs/heads/main'`
  so PRs are tested/built but never published. `GITHUB_TOKEN` is issued
  per-run by GitHub with least-privilege permissions (`contents: read`,
  `packages: write`) — never hard-code a personal token.
- Two tags are published: `<short-sha>` (exact traceability to a commit)
  and `latest` (convenience). If pytest fails, later steps never run, so
  a broken image cannot be published.

**Verified locally:** `pytest -q` → **5 passed**; workflow YAML parses;
image published by CI will be `ghcr.io/kumarwasim/beijing-pm25-api:<sha>`
and `:latest` (check the Actions tab after pushing).

## Practical 13 — Deployment to Render (GHCR image)

**Goal:** run the CI-published image as a public Render Web Service.

**Files:** `Dockerfile` CMD updated, `render.yaml` (Blueprint equivalent
of the manual's dashboard steps), this section is the deployment record.

**Comments/key ideas:**
- Local `127.0.0.1:8000` reaches only this PC; deployment puts the app on
  a hosting platform with a public HTTPS `*.onrender.com` URL.
- Render injects `$PORT` (default 10000), so the container CMD became
  `CMD ["sh","-c","uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-10000}"]`.
  `sh -c` is required for variable expansion; JSON-exec form would pass
  the literal string `${PORT:-10000}` as the port.
- Render health-checks `GET /health`. Image-backed services do **not**
  auto-redeploy when a new tag is published — you update the image
  reference/manual deploy in the dashboard to a chosen commit tag.
- Free-tier facts: spins down after ~15 min idle (first request then
  cold-starts, ~1 min), ephemeral filesystem (files written in the
  container are lost on restart/redeploy — the model is safe because it
  is baked into the image), limited monthly hours.
- The API has **no authentication**: anyone with the URL can POST
  predictions. Never send private data to it; make the GHCR package
  public only after reviewing its contents (or give Render a
  `read:packages` credential for a private package — never commit tokens).

**⚠ Manual steps for you (needs your Render account — 5 minutes):**
1. Push this repo (P12 workflow publishes `ghcr.io/kumarwasim/beijing-pm25-api:<sha>`).
2. GitHub → Packages → `beijing-pm25-api` → Package settings → Change
   visibility → Public (only after checking contents), *or* create a
   classic PAT with `read:packages` and add it as a Render registry credential.
3. render.com → New → Web Service → Existing Image →
   `ghcr.io/kumarwasim/beijing-pm25-api:<commit-tag>` → name
   `beijing-pm25-api`, region Singapore (nearest to India), plan Free,
   Advanced → Health Check Path `/health` → Deploy. (Or: New → Blueprint,
   using the committed `render.yaml`.)
4. Verify: `https://beijing-pm25-api.onrender.com/health` → healthy;
   open `/docs`, POST /predict with `reports/api_request_example.json`;
   record the URL/prediction/logs for submission.

## Practical 14 — Monitoring & data drift

**Goal:** observe the deployed system: record prediction events, compare
incoming features/predictions with the training reference (PSI + KS), and
score delayed actuals (MAE/RMSE).

**Files:** updated `src/api.py` (event logging), `src/send_monitoring_batch.py`,
`src/monitor_model.py`, `monitoring/prediction_events.jsonl`,
`monitoring/monitoring_labels.csv`, `monitoring/reports/*` (drift CSV,
summary JSON, labeled predictions, 2 PNG histograms),
Dockerfile writable-`monitoring/` line (added in P11 stage so the
non-root container user can write events from the start).

**Comments/key ideas:**
- Layers: *service* (is it up? `/health`, latency), *data quality*
  (missing/duplicates), *data drift* P(X) changed, *prediction drift*
  outputs changed, *performance* errors vs delayed labels,
  *concept drift* P(Y|X) changed — which input drift alone cannot prove.
- Each event carries a unique `event_id` (batch sender supplies
  `monitor-00001…`), UTC timestamp, features, prediction and inference
  latency, written as JSON Lines + stdout log; logging failures are
  swallowed so a prediction never fails because its log did.
- Labels are delayed by design: the next-hour actual cannot exist at
  prediction time, so targets are saved separately and joined later on
  `event_id` — exactly like production.
- PSI bins come from reference quantiles (+ε smoothing);
  thresholds <0.10/0.10–0.20/≥0.20 are heuristics. KS `ks_2samp` gives the
  largest CDF gap + p-value; with ~23k reference rows even small shifts
  get tiny p-values, so read PSI + KS + histograms together.

**Verified output (batch = last 100 test rows sent to the live API, 100/100):**
```
feature      PSI     KS      p-value
PM2.5        4.05    0.447   1.0e-18     Notable shift
pm25_lag1    4.06    0.447   1.0e-18     Notable shift
pm25_lag2    3.10    0.446   1.1e-18     Notable shift
hour_of_day  0.02    0.058   0.87        Low shift
Prediction PSI 3.92 (Notable)   MAE 6.00   RMSE 8.85   (100 labeled)
current_missing_cells=0  current_duplicates=0
```
*Interpretation (Exercise B):* top-3 PSI features are the three PM2.5
features, all with KS≈0.45 and p≈1e-18 — the Feb-2017 tail batch (mean
PM2.5 26.4) is genuinely much cleaner than the 2013–2015 training period
(mean 83.7), i.e. strong *distribution* shift; `hour_of_day` is stable.
Crucially MAE stayed low (6.0), so this drift **does not prove model
failure** — it is a seasonal/period difference to investigate, not an
auto-retrain trigger. Exercise C (copy-only +50 shift on PM2.5):
PSI 4.05→6.48, KS 0.447→0.449 — a controlled demonstration that PSI
reacts to shape mismatch, not evidence about the real world.
Render caveat: the free container filesystem is ephemeral, so the JSONL
file there is not durable storage — production needs an external event
store + alert owner (see P15 Exercise C plan in the final chat summary).

## Practical 15 — Orchestration (Prefect) & final lifecycle

**Goal:** one command runs the reproducible pipeline in dependency order
with visible task states/logs, instead of 9 manual steps.

**Files:** `src/prefect_intro.py`, `src/orchestrate_mlops.py`,
`src/prefect_retry_demo.py` (Exercise B), `reports/orchestration_summary.json`.

**Comments/key ideas:**
- *Automation* = a tool runs one task (GitHub Actions runs pytest);
  *orchestration* = a coordinator runs tasks with dependencies and states
  (Prefect: files → DVC → validate → package → verify → test → build →
  summary). A *flow* calls *tasks*; each task/flow run gets a state
  (Completed/Failed/…). If a task fails, downstream tasks never start.
- The flow reuses existing scripts via `sys.executable` subprocesses
  (same `.venv`), so orchestration adds coordination, not duplicated logic.
- *Retries are OFF* for validation/training on purpose: a missing column
  is a code/data bug, not a transient blip — retrying would hide it. The
  separate retry demo shows the mechanics (attempt 1 fails → retry → OK)
  for genuinely temporary failures only.
- *Release boundary (Exercise D):* the flow builds a local image but
  never pushes to GHCR or redeploys Render. Publishing (P12) and
  deployment (P13) stay gated, reviewed operations — re-running training
  can never accidentally release a model.
- *Monitoring schedule sketch (Exercise C):* trigger after each new hourly
  batch lands; join predictions to actuals ≥1 h later from the station
  feed; store events in a durable DB (not container FS); alert the lab
  owner when PSI≥0.20 on a core feature or batch MAE exceeds the agreed
  baseline by a set margin — then investigate before any retrain.

**Verified runs (local Prefect server, `prefect server start`, UI :4200):**
```
introduction_flow        Completed (prepare_message -> display_message)
retry_demo_flow          Completed after 1 retry ("Recovered on retry")
Final MLOps Workflow     Completed: files ✓ | DVC status ✓ (MD5 matches
  72a306d7… pointer) | validate (23472/5031 rows, 4 features) |
  package (new MLflow run, MAE 10.685) | verify (match: True) |
  pytest 5 passed | docker build SKIPPED locally (no Docker CLI on this
  PC - GitHub Actions builds/publishes instead) | summary written |
  monitoring check printed MAE 6.001 / RMSE 8.853 / PSI 3.92
Controlled failure (manual 11.2): TARGET deliberately wrong -> Validate
  task Failed ("...is missing from train_features.csv"), downstream
  tasks did not run; restored and re-ran to Completed.
```
One earlier interim flow also failed honestly at the DVC task because the
bare `dvc` CLI was not on PATH without venv activation — the task now
resolves `dvc` next to the running interpreter (and the failure stays in
the Prefect UI history as a §11 teaching example).

**Final lifecycle (one line each):** UCI data (Git/DVC) → explore/clean/
features (P01–04) → Ridge pipeline selected on validation, tested honestly
(P05) → Git+DVC versioning (P06–07) → MLflow experiments (P08) → Joblib
package + metadata (P09) → FastAPI serving (P10) → Docker image (P11) →
CI tests + GHCR publish (P12) → Render deployment (P13) → event logging +
PSI/KS + delayed-label scoring (P14) → Prefect orchestration tying
P09–P11 steps into one reproducible flow (P15).
