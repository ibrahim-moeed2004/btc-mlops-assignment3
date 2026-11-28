import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from airflow.dag_processing.dagbag import DagBag

dagbag = DagBag(dag_folder="/opt/airflow/dags")
assert not dagbag.import_errors

dag = dagbag.get_dag("btc_forecast_daily")
assert dag is not None

promotion = dag.task_dict["promote_model"].python_callable
namespace = promotion.__globals__

required_files = [
    "btc_xgb_model.json",
    "metrics.json",
    "btc_history.csv",
]

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    candidate = root / "candidate"
    production = root / "production"

    candidate.mkdir()
    production.mkdir()

    # Use a known-working model as an integration fixture.
    # This is NOT a genuine model evaluation or approval.
    for filename in required_files:
        shutil.copy2(
            Path("/shared/models") / filename,
            candidate / filename,
        )

    metadata = json.loads((candidate / "metrics.json").read_text(encoding="utf-8"))

    evaluation = {
        "approved": True,
        "candidate_dir": str(candidate),
        "model_version": metadata["model_version"],
    }

    def mock_context():
        return {"run_id": "integration_test_promotion"}

    with patch.dict(
        namespace,
        {
            "PRODUCTION_DIR": production,
            "get_current_context": mock_context,
        },
    ):
        # First registration.
        first = promotion(evaluation)

        manifest = json.loads((production / "active_model.json").read_text())

        version_dir = production / "versions" / first["version"]

        assert manifest["version"] == first["version"]
        assert all((version_dir / filename).is_file() for filename in required_files)

        print("PASS: Model artifacts registered")
        print("PASS: Active manifest created")
        print("PASS: All three artifacts verified")

        # Retry the exact same promotion.
        second = promotion(evaluation)

        assert second["version"] == first["version"]
        assert second["previous_manifest"] is None

        print("PASS: Promotion retry successful")

        # A rejected candidate must not be promoted.
        rejected = dict(evaluation)
        rejected["approved"] = False

        try:
            promotion(rejected)
        except ValueError:
            print("PASS: Rejected candidate blocked")
        else:
            raise AssertionError("Rejected model was promoted!")

        print("PASS: Isolated promotion test completed")

print("PASS: Temporary test storage cleaned up")
