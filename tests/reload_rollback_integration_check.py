import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from airflow.dag_processing.dagbag import DagBag

# Load the actual Airflow DAG and reload task.
dagbag = DagBag(dag_folder="/opt/airflow/dags")

assert not dagbag.import_errors

dag = dagbag.get_dag("btc_forecast_daily")
assert dag is not None

reload_task = dag.task_dict["reload_api"].python_callable
namespace = reload_task.__globals__

test_env = {
    "FLASK_API_URL": "http://mock-flask:5000",
    "MODEL_RELOAD_TOKEN": "integration-test-token",
}


def make_response(payload):
    response = Mock()
    response.status_code = 200
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


with tempfile.TemporaryDirectory() as temporary:
    production = Path(temporary)
    manifest = production / "active_model.json"

    old_manifest = json.dumps({"version": "previous_model"})
    new_manifest = json.dumps({"version": "test_model"})

    promotion = {
        "version": "test_model",
        "model_version": "TEST_VERSION_001",
        "previous_manifest": old_manifest,
    }

    # Redirect the real task to temporary storage.
    with (
        patch.dict(namespace, {"PRODUCTION_DIR": production}),
        patch.dict(os.environ, test_env),
    ):

        # TEST 1: Successful reload.
        manifest.write_text(new_manifest, encoding="utf-8")

        reload_response = make_response(
            {
                "status": "reloaded",
                "model_version": "TEST_VERSION_001",
            }
        )

        health_response = make_response(
            {
                "status": "ok",
                "model_loaded": True,
                "model_version": "TEST_VERSION_001",
            }
        )

        with (
            patch.object(requests, "post", return_value=reload_response) as post,
            patch.object(requests, "get", return_value=health_response) as get,
        ):
            reload_task(promotion)

            assert post.call_count == 1
            assert get.call_count == 1

        assert json.loads(manifest.read_text())["version"] == "test_model"

        print("PASS: Successful model reload")
        print("PASS: Expected model version verified")

        # TEST 2: Failed reload restores the previous manifest.
        manifest.write_text(new_manifest, encoding="utf-8")

        failed_request = requests.exceptions.ConnectionError(
            "Simulated Flask connection failure"
        )

        rollback_response = make_response(
            {
                "status": "reloaded",
                "model_version": "PREVIOUS_VERSION",
            }
        )

        with patch.object(
            requests,
            "post",
            side_effect=[failed_request, rollback_response],
        ) as post:
            try:
                reload_task(promotion)
            except requests.exceptions.ConnectionError:
                pass
            else:
                raise AssertionError("Expected reload failure was not raised")

            assert post.call_count == 2

        restored = json.loads(manifest.read_text())

        assert restored["version"] == "previous_model"

        print("PASS: Failed reload detected")
        print("PASS: Previous manifest restored")
        print("PASS: Rollback reload attempted")

        # TEST 3: No previous manifest means return to seed model.
        manifest.write_text(new_manifest, encoding="utf-8")

        seed_promotion = {
            **promotion,
            "previous_manifest": None,
        }

        with patch.object(
            requests,
            "post",
            side_effect=[failed_request, rollback_response],
        ) as post:
            try:
                reload_task(seed_promotion)
            except requests.exceptions.ConnectionError:
                pass
            else:
                raise AssertionError("Expected reload failure was not raised")

            assert post.call_count == 2

        assert not manifest.exists()

        print("PASS: Original seed configuration restored")

print("PASS: Temporary integration storage cleaned up")
print("PASS: All reload and rollback checks completed")
