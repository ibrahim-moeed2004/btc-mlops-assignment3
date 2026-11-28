import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pendulum
import requests
from airflow.sdk import dag, get_current_context, task

PROJECT_DIR = Path("/opt/airflow/project")
PRODUCTION_DIR = Path("/shared/models")
sys.path.insert(0, str(PROJECT_DIR))

from src.etl_fetch import fetch_bitcoin_data  # noqa: E402
from src.train_forecast import load_data, make_features  # noqa: E402


@dag(
    dag_id="btc_forecast_daily",
    description="Daily Bitcoin forecasting with conditional model promotion",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 11, 28, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["bitcoin", "mlops", "forecasting"],
)
def btc_forecast_pipeline():

    @task(retries=2, retry_delay=timedelta(minutes=5))
    def fetch_data():
        data = fetch_bitcoin_data()
        print(f"Fetched {len(data)} completed daily records")
        return len(data)

    @task
    def preprocess_data(record_count):
        data = load_data()

        if len(data) != record_count:
            raise ValueError("Fetched and loaded record counts differ.")

        prices = data["Close"].to_numpy(dtype=float)
        latest_features = make_features(prices)

        processed_dir = PROJECT_DIR / "data" / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)

        features = pd.DataFrame(
            {
                "Date": data["Date"],
                "Close": data["Close"],
                "ma_7": data["Close"].rolling(7).mean(),
                "ma_30": data["Close"].rolling(30).mean(),
                "volatility_7": data["Close"].rolling(7).std(),
            }
        )

        output_file = processed_dir / "btc_features.csv"
        features.dropna().to_csv(output_file, index=False)

        print(f"Processed {len(data)} historical records")
        print(f"Latest model features: {latest_features.tolist()}")
        print(f"Saved processed dataset: {output_file}")

        return str(output_file)

    @task
    def train_model(processed_file):
        if not Path(processed_file).is_file():
            raise FileNotFoundError(processed_file)

        context = get_current_context()
        run_id = context["run_id"]
        run_key = hashlib.sha256(run_id.encode()).hexdigest()[:16]

        candidate_dir = PROJECT_DIR / "data" / "candidates" / run_key
        candidate_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["BTC_MODEL_DIR"] = str(candidate_dir)

        print(f"Training candidate for: {run_id}")
        print(f"Candidate directory: {candidate_dir}")

        subprocess.run(
            [sys.executable, "-m", "src.train_forecast"],
            cwd=str(PROJECT_DIR),
            env=env,
            check=True,
        )

        required_files = [
            "btc_xgb_model.json",
            "metrics.json",
            "btc_history.csv",
            "forecast.csv",
            "validation.csv",
        ]

        for filename in required_files:
            if not (candidate_dir / filename).is_file():
                raise FileNotFoundError(f"Missing candidate artifact: {filename}")

        print("Candidate training completed")
        return str(candidate_dir)

    @task
    def evaluate_model(candidate_directory):
        metrics_file = Path(candidate_directory) / "metrics.json"

        with open(metrics_file, encoding="utf-8") as file:
            metadata = json.load(file)

        model_mae = float(metadata["validation_metrics"]["mae"])
        baseline_mae = float(metadata["baseline_metrics"]["mae"])

        approved = model_mae >= 0 and baseline_mae >= 0 and model_mae <= baseline_mae

        print("----- MODEL EVALUATION -----")
        print(f"XGBoost MAE: {model_mae:.4f}")
        print(f"Baseline MAE: {baseline_mae:.4f}")
        print(f"Model version: {metadata['model_version']}")
        print(f"Decision: {'APPROVED' if approved else 'REJECTED'}")

        return {
            "approved": approved,
            "candidate_dir": candidate_directory,
            "model_mae": model_mae,
            "baseline_mae": baseline_mae,
            "model_version": metadata["model_version"],
        }

    @task.branch
    def choose_promotion_path(evaluation):
        if evaluation["approved"]:
            print("Candidate approved: proceeding to registration")
            return "promote_model"

        print("Candidate rejected: production model unchanged")
        return "reject_model"

    @task
    def reject_model(evaluation):
        print("----- MODEL NOT PROMOTED -----")
        print(f"Rejected candidate: {evaluation['model_version']}")
        print("Reason: candidate failed the acceptance criterion")
        print("The production model and active manifest were not changed")

    @task
    def promote_model(evaluation):
        if not evaluation["approved"]:
            raise ValueError("Cannot promote a rejected candidate.")

        from xgboost import XGBRegressor

        candidate_dir = Path(evaluation["candidate_dir"])
        run_id = get_current_context()["run_id"]
        run_key = hashlib.sha256(run_id.encode()).hexdigest()[:12]

        version = f"{evaluation['model_version']}_{run_key}"

        versions_dir = PRODUCTION_DIR / "versions"
        versions_dir.mkdir(parents=True, exist_ok=True)

        staging_dir = versions_dir / f".staging_{version}"
        version_dir = versions_dir / version

        manifest_path = PRODUCTION_DIR / "active_model.json"
        previous_state_file = version_dir / ".previous_active.json"

        required_files = [
            "btc_xgb_model.json",
            "metrics.json",
            "btc_history.csv",
        ]

        # Register the model only if this run has not already done so.
        if not version_dir.exists():
            if staging_dir.exists():
                shutil.rmtree(staging_dir)

            previous_manifest = (
                manifest_path.read_text(encoding="utf-8")
                if manifest_path.exists()
                else None
            )

            staging_dir.mkdir()

            try:
                for filename in required_files:
                    source = candidate_dir / filename

                    if not source.is_file():
                        raise FileNotFoundError(source)

                    shutil.copy2(source, staging_dir / filename)

                # Preserve rollback information across retries.
                state_file = staging_dir / ".previous_active.json"
                state_file.write_text(
                    json.dumps({"manifest": previous_manifest}),
                    encoding="utf-8",
                )

                # Publish the complete directory atomically.
                os.replace(staging_dir, version_dir)

            except Exception:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir)
                raise

        else:
            print("Model version already registered; verifying artifacts")

        # Always validate registered artifacts, including on retries.
        for filename in required_files:
            artifact = version_dir / filename

            if not artifact.is_file():
                raise FileNotFoundError(artifact)

        model = XGBRegressor()
        model.load_model(str(version_dir / "btc_xgb_model.json"))

        with open(version_dir / "metrics.json", encoding="utf-8") as file:
            copied_metadata = json.load(file)

        history = pd.read_csv(version_dir / "btc_history.csv")

        if history.empty or "Close" not in history.columns:
            raise ValueError("Registered model history is invalid.")

        if history["Close"].isnull().any():
            raise ValueError("Registered history contains missing prices.")

        if (history["Close"] <= 0).any():
            raise ValueError("Registered history contains invalid prices.")

        if copied_metadata["model_version"] != evaluation["model_version"]:
            raise ValueError("Registered model version mismatch.")

        if not previous_state_file.is_file():
            raise RuntimeError("Missing rollback information.")

        previous_state = json.loads(previous_state_file.read_text(encoding="utf-8"))
        previous_manifest = previous_state["manifest"]

        # Activate only after all artifacts are verified.
        temporary_manifest = PRODUCTION_DIR / f".active_{run_key}.tmp"

        temporary_manifest.write_text(
            json.dumps({"version": version}, indent=2),
            encoding="utf-8",
        )

        os.replace(temporary_manifest, manifest_path)

        print("----- MODEL PROMOTION -----")
        print(f"Registered directory: {version_dir}")
        print(f"Activated version: {version}")
        print("All required artifacts validated")

        return {
            "version": version,
            "model_version": evaluation["model_version"],
            "previous_manifest": previous_manifest,
        }

    @task
    def reload_api(promotion):
        api_url = os.environ["FLASK_API_URL"].rstrip("/")
        token = os.environ["MODEL_RELOAD_TOKEN"]
        expected_version = promotion["model_version"]

        headers = {"X-Reload-Token": token}

        try:
            response = requests.post(
                f"{api_url}/reload",
                headers=headers,
                timeout=60,
            )
            response.raise_for_status()

            result = response.json()

            if (
                result.get("status") != "reloaded"
                or result.get("model_version") != expected_version
            ):
                raise RuntimeError("Unexpected model reload response.")

            health = requests.get(
                f"{api_url}/health",
                timeout=15,
            )
            health.raise_for_status()

            actual_version = health.json().get("model_version")

            if actual_version != expected_version:
                raise RuntimeError("Flask is not serving the expected version.")

            print("----- MODEL RELOAD SUCCESSFUL -----")
            print(f"Active model version: {actual_version}")

        except Exception:
            print("Reload failed. Restoring previous active model.")

            manifest_path = PRODUCTION_DIR / "active_model.json"
            previous = promotion["previous_manifest"]

            if previous is None:
                manifest_path.unlink(missing_ok=True)
            else:
                rollback_path = PRODUCTION_DIR / ".rollback_model.tmp"
                rollback_path.write_text(previous, encoding="utf-8")
                os.replace(rollback_path, manifest_path)

            # Attempt to restore the previous in-memory model.
            try:
                rollback_response = requests.post(
                    f"{api_url}/reload",
                    headers=headers,
                    timeout=60,
                )
                rollback_response.raise_for_status()
                print("Previous model reloaded successfully")
            except Exception:
                print("WARNING: Previous model reload also failed")

            raise

    count = fetch_data()
    processed_file = preprocess_data(count)
    candidate_dir = train_model(processed_file)
    evaluation = evaluate_model(candidate_dir)

    branch = choose_promotion_path(evaluation)

    rejected = reject_model(evaluation)
    promoted = promote_model(evaluation)
    reload_api(promoted)

    branch >> [rejected, promoted]


btc_forecast_pipeline()
