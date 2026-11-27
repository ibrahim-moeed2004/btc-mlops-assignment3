
import math

import pytest

from app.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] is not None
    assert data["uptime_seconds"] >= 0


def test_predict_default(client):
    response = client.post("/predict", json={})

    assert response.status_code == 200

    data = response.get_json()

    assert data["forecast_days"] == 7
    assert len(data["predictions"]) == 7

    dates = []

    for prediction in data["predictions"]:
        assert prediction["predicted_close"] >= 0
        assert math.isfinite(prediction["predicted_close"])
        dates.append(prediction["date"])

    from datetime import date, timedelta

    parsed_dates = [date.fromisoformat(d) for d in dates]

    for i in range(1, len(parsed_dates)):
        assert parsed_dates[i] - parsed_dates[i - 1] == timedelta(
            days=1
        )


def test_predict_three_days(client):
    response = client.post(
        "/predict",
        json={"forecast_days": 3},
    )

    assert response.status_code == 200
    assert len(response.get_json()["predictions"]) == 3


def test_invalid_forecast_days(client):
    for invalid_value in [0, 8, -1, "seven", 2.5, True]:
        response = client.post(
            "/predict",
            json={"forecast_days": invalid_value},
        )

        assert response.status_code == 400
        assert "error" in response.get_json()


def test_non_json_request(client):
    response = client.post(
        "/predict",
        data="invalid body",
        content_type="text/plain",
    )

    assert response.status_code == 400


def test_invalid_custom_history(client):
    response = client.post(
        "/predict",
        json={
            "forecast_days": 7,
            "historical_prices": [50000, 51000],
            "last_date": "2026-11-25",
        },
    )

    assert response.status_code == 400


def test_valid_custom_history(client):
    from datetime import date, timedelta

    historical_prices = [
        float(50000 + i * 100)
        for i in range(40)
    ]

    response = client.post(
        "/predict",
        json={
            "forecast_days": 7,
            "historical_prices": historical_prices,
            "last_date": "2026-11-25",
        },
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["predictions"]) == 7

    assert data["predictions"][0]["date"] == "2026-11-26"
    assert data["predictions"][-1]["date"] == "2026-12-02"

    for prediction in data["predictions"]:
        assert math.isfinite(prediction["predicted_close"])
        assert prediction["predicted_close"] >= 0


def test_metrics(client):
    response = client.get("/metrics")

    assert response.status_code == 200

    data = response.get_json()

    assert data["model_type"] == "XGBoost"

    for metric in ["mae", "rmse", "mape"]:
        assert metric in data["validation_metrics"]
        assert math.isfinite(data["validation_metrics"][metric])

        assert metric in data["baseline_metrics"]


def test_reload_unauthorized(client, monkeypatch):
    monkeypatch.setenv(
        "MODEL_RELOAD_TOKEN",
        "pytest-secret-token",
    )

    response = client.post(
        "/reload",
        headers={"X-Reload-Token": "wrong-token"},
    )

    assert response.status_code == 401
    assert response.get_json()["error"] == "Unauthorized."


def test_reload_authorized(client, monkeypatch):
    monkeypatch.setenv(
        "MODEL_RELOAD_TOKEN",
        "pytest-secret-token",
    )

    response = client.post(
        "/reload",
        headers={
            "X-Reload-Token": "pytest-secret-token"
        },
    )

    assert response.status_code == 200
    assert response.get_json()["status"] == "reloaded"


def test_reload_without_configuration(client, monkeypatch):
    monkeypatch.delenv("MODEL_RELOAD_TOKEN", raising=False)

    response = client.post("/reload")

    assert response.status_code == 503


def test_invalid_last_date(client):
    response = client.post(
        "/predict",
        json={
            "historical_prices": [50000.0] * 40,
            "last_date": "not-a-date",
        },
    )

    assert response.status_code == 400
