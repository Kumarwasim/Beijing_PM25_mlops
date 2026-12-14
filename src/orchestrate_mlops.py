"""
Practical 15 - Final end-to-end MLOps orchestration flow (Prefect).

Purpose:
    One command runs the whole reproducible lifecycle in dependency order,
    instead of a human remembering 8 manual steps in the right sequence:

      1 Check project files      (fail fast on missing inputs)
      2 Check DVC data status    (tracked dataset still matches metadata)
      3 Validate train/test data (target + feature compatibility)
      4 Train and package model  (src/package_model.py + new MLflow run)
      5 Verify saved model       (inference + repeatability, no retraining)
      6 Run FastAPI tests        (pytest, 5 tests)
      7 Build Docker image       (only after every check above passed)
      8 Write workflow summary   (reports/orchestration_summary.json)
      9 Check monitoring report  (Exercise A extension; never fails flow)

    Failure propagation: if any task raises, Prefect marks it Failed and
    downstream tasks do NOT run - e.g. no Docker image is ever built from
    an unpackaged/unverified model. Retries stay OFF for validation/
    training so real errors surface instead of being hidden.

Release boundary (Exercise D):
    This flow builds a LOCAL Docker image only. It never pushes to GHCR
    and never redeploys Render - publishing/deploying stay controlled
    operations in GitHub Actions (P12) + Render (P13), so re-running
    training can never accidentally release an unreviewed model.

Adaptations for THIS project (manual 4.2/4.3 instructs students to align
names): split files are train_features.csv/test_features.csv and the
target is target_pm25_next_hour. On a machine without Docker Desktop the
build task logs a clear skip (CI already builds/publishes the image);
with Docker installed it builds beijing-pm25-api:orchestrated-final.

Run (project root, .venv active, Prefect server optional):
    python src/orchestrate_mlops.py
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import subprocess
import sys

import pandas as pd
from prefect import flow, task, get_run_logger

ROOT = Path(__file__).resolve().parents[1]
TARGET = "target_pm25_next_hour"  # our Practical 04 target column name
DOCKER_IMAGE = "beijing-pm25-api:orchestrated-final"


def run_command(command, step_name):
    """Run a command from the project root; raise RuntimeError on failure.

    Zero exit code = success. Non-zero raises, which Prefect records as a
    Failed task state and stops dependent downstream tasks.
    """
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed with exit code {result.returncode}"
        )
    return {
        "step": step_name,
        "return_code": result.returncode
    }


@task(name="Check project files", log_prints=True)
def check_project_files():
    """Task 1: verify every input the later tasks need actually exists."""
    required = [
        "data/processed/train_features.csv",
        "data/processed/test_features.csv",
        "data/raw/PRSA_Data_Aotizhongxin_20130301-20170228.csv.dvc",
        "src/package_model.py",
        "src/predict_with_package.py",
        "src/verify_model.py",
        "src/api.py",
        "tests/test_api.py",
        "Dockerfile",
        "requirements-docker.txt",
        ".dvc/config"
    ]
    missing = [
        file_name for file_name in required
        if not (ROOT / file_name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Required project files are missing: {missing}"
        )
    print("All required project files are present.")
    return {"project_root": str(ROOT), "files_checked": len(required)}


@task(name="Check DVC data status", log_prints=True)
def check_dvc_status():
    """Task 2: DVC status + independent MD5 check of the tracked dataset.

    The manual runs `dvc status`. We additionally verify the raw CSV's
    MD5 against the .dvc pointer file, because this project's DVC remote
    is a local folder on the student's PC (not reachable from CI/second
    machines) - the hash check proves the workspace file is the tracked
    version regardless of remote availability.
    """
    print("Checking the DVC-tracked workspace data.")
    # Resolve the dvc CLI next to this interpreter first: when scripts are
    # launched as `.venv\Scripts\python ...` without shell activation,
    # bare "dvc" is not on PATH even though it is installed in the venv.
    dvc_exe = Path(sys.executable).parent / (
        "dvc.exe" if sys.platform.startswith("win") else "dvc"
    )
    dvc_command = str(dvc_exe) if dvc_exe.exists() else "dvc"
    result = run_command([dvc_command, "status"], "DVC status check")

    csv_path = ROOT / "data/raw/PRSA_Data_Aotizhongxin_20130301-20170228.csv"
    pointer_path = csv_path.with_suffix(".csv.dvc")
    if csv_path.exists() and pointer_path.exists():
        expected = None
        for line in pointer_path.read_text(encoding="utf-8").splitlines():
            if "md5:" in line:
                expected = line.split("md5:")[1].strip()
        actual = hashlib.md5(csv_path.read_bytes()).hexdigest()
        print(f"Dataset MD5: actual={actual} expected={expected}")
        if expected and actual != expected:
            raise ValueError(
                "Raw dataset MD5 does not match the DVC pointer file."
            )
        result["dataset_md5_matches_dvc_pointer"] = (actual == expected)
    return result


@task(name="Validate training and test data", log_prints=True)
def validate_datasets():
    """Task 3: target present, numeric features exist and match in test."""
    train_path = ROOT / "data" / "processed" / "train_features.csv"
    test_path = ROOT / "data" / "processed" / "test_features.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if TARGET not in train_df.columns:
        raise ValueError(f"{TARGET} is missing from train_features.csv.")
    if TARGET not in test_df.columns:
        raise ValueError(f"{TARGET} is missing from test_features.csv.")
    numeric_columns = train_df.select_dtypes(
        include="number"
    ).columns.tolist()
    features = [c for c in numeric_columns if c != TARGET]
    if not features:
        raise ValueError("No numeric feature columns were found.")
    missing_test_features = [
        c for c in features if c not in test_df.columns
    ]
    if missing_test_features:
        raise ValueError(
            f"Test data is missing features: {missing_test_features}"
        )
    if train_df[TARGET].dropna().empty:
        raise ValueError("Training target contains no usable values.")
    if test_df[TARGET].dropna().empty:
        raise ValueError("Test target contains no usable values.")
    print("Training rows:", len(train_df))
    print("Test rows:", len(test_df))
    print("Target:", TARGET)
    print("Numeric feature count:", len(features))
    return {
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "target": TARGET,
        "features": features
    }


@task(name="Train and package model", log_prints=True)
def package_model():
    """Task 4: run the existing P09 script (same interpreter via sys.executable,
    so child scripts use this project's .venv). Creates a NEW MLflow run."""
    print("Running the existing model packaging script.")
    return run_command(
        [sys.executable, "src/package_model.py"],
        "Model packaging"
    )


@task(name="Verify saved model", log_prints=True)
def verify_model_package():
    """Task 5: separate-program inference + repeat-prediction verification."""
    run_command(
        [sys.executable, "src/predict_with_package.py"],
        "Packaged model inference"
    )
    return run_command(
        [sys.executable, "src/verify_model.py"],
        "Model repeatability verification"
    )


@task(name="Run FastAPI tests", log_prints=True)
def run_api_tests():
    """Task 6: the Practical 12 pytest suite against the new package."""
    return run_command(
        [sys.executable, "-m", "pytest", "-q"],
        "FastAPI automated tests"
    )


@task(name="Build Docker image", log_prints=True)
def build_docker_image():
    """Task 7: build LOCALLY only (never push - see release boundary above).

    If Docker Desktop/CLI is unavailable on this machine, log a clear
    skip instead of crashing the whole flow: GitHub Actions (P12)
    already builds and publishes this same Dockerfile on its runner,
    and the summary records the skip honestly. With Docker present,
    a failed build still fails the task and stops the flow.
    """
    if shutil.which("docker") is None:
        print(
            "WARNING: docker CLI not found on this machine - skipping "
            "local image build. Install Docker Desktop to build here; "
            "GitHub Actions (Practical 12) builds/publishes the image."
        )
        return {
            "step": "Docker image build",
            "skipped": True,
            "reason": "docker CLI not found (no Docker Desktop/WSL here)",
            "image": DOCKER_IMAGE,
        }
    print("Building:", DOCKER_IMAGE)
    result = run_command(
        ["docker", "build", "-t", DOCKER_IMAGE, "."],
        "Docker image build"
    )
    result["image"] = DOCKER_IMAGE
    result["skipped"] = False
    return result


@task(name="Write workflow summary", log_prints=True)
def write_workflow_summary(data_result, docker_result):
    """Task 8: durable JSON evidence of what this flow run produced."""
    docker_skipped = bool(docker_result.get("skipped"))
    summary = {
        "workflow": "Beijing PM2.5 end-to-end MLOps workflow",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "target": data_result["target"],
        "training_rows": data_result["training_rows"],
        "test_rows": data_result["test_rows"],
        "feature_count": len(data_result["features"]),
        "features": data_result["features"],
        "model_file": "models/pm25_model.joblib",
        "model_metadata": "models/metadata.json",
        "mlflow_tracking_directory": "mlruns/",
        "docker_image": DOCKER_IMAGE,
        "docker_build_skipped_locally": docker_skipped,
        "docker_skip_reason": docker_result.get("reason"),
        # Honest status: everything except a locally-impossible Docker
        # build completed; CI provides the image-build evidence.
        "status": (
            "completed (docker build skipped locally: no Docker CLI; "
            "image built/published by GitHub Actions)"
            if docker_skipped else "completed"
        )
    }
    output_dir = ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "orchestration_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )
    print("Workflow summary saved:", summary_path)
    return str(summary_path)


@task(name="Check monitoring report", log_prints=True)
def check_monitoring_report():
    """Exercise A extension: report latest monitoring metrics if present.

    Deliberately NEVER fails the flow: monitoring is a downstream,
    optional observation step - "not run yet" is a valid answer.
    """
    summary_path = ROOT / "monitoring" / "reports" / "monitoring_summary.json"
    if not summary_path.exists():
        print("Monitoring has not been run yet (no monitoring_summary.json).")
        return {"monitoring_available": False}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    print("Latest monitoring report found:")
    print("  MAE:", data.get("MAE_after_labels_available"))
    print("  RMSE:", data.get("RMSE_after_labels_available"))
    print("  Prediction PSI:", data.get("prediction_PSI"))
    return {"monitoring_available": True, **data}


@flow(
    name="Beijing PM2.5 Final MLOps Workflow",
    log_prints=True
)
def final_mlops_workflow():
    """The orchestrated lifecycle: tasks run strictly in dependency order,
    and any failure stops all downstream tasks (Prefect Failed state)."""
    logger = get_run_logger()
    logger.info("Starting the final Beijing PM2.5 MLOps workflow.")
    check_project_files()
    check_dvc_status()
    data_result = validate_datasets()
    package_model()
    verify_model_package()
    run_api_tests()
    docker_result = build_docker_image()
    summary_path = write_workflow_summary(data_result, docker_result)
    check_monitoring_report()  # Exercise A: optional, non-failing
    logger.info("All workflow tasks completed successfully.")
    logger.info("Final summary: %s", summary_path)
    return summary_path


if __name__ == "__main__":
    final_mlops_workflow()
