
import json
import os
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from xgboost import XGBRegressor

from src.train_forecast import recursive_forecast


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", str(BASE_DIR / "models"))
)

MODEL_FILE = MODEL_DIR / "btc_xgb_model.json"
METRICS_FILE = MODEL_DIR / "metrics.json"
HISTORY_FILE = MODEL_DIR / "btc_history.csv"

app = Flask(__name__)
start_time = time.monotonic()

# Protect model updates while serving predictions.
model_lock = threading.RLock()

model = None
metadata = {}
history = None


def load_artifacts():
    """Load the model, metadata and historical price data."""
    global model, metadata, history

    required_files = [
        MODEL_FILE,
        METRICS_FILE,
        HISTORY_FILE,
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {file.name}"
            )

    new_model = XGBRegressor()
    new_model.load_model(str(MODEL_FILE))

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        new_metadata = json.load(file)

    new_history = pd.read_csv(HISTORY_FILE)
    new_history["Date"] = pd.to_datetime(
        new_history["Date"], utc=True
    )

    if new_history.empty or new_history["Close"].isnull().any():
        raise ValueError("Invalid model history.")

    if (new_history["Close"] <= 0).any():
        raise ValueError("History contains invalid prices.")

    # Replace the complete set only after loading succeeds.
    with model_lock:
        model = new_model
        metadata = new_metadata
        history = new_history


@app.route("/health", methods=["GET"])
def health():
    with model_lock:
        is_ready = model is not None
        version = metadata.get("model_version")

    return jsonify({
        "status": "ok" if is_ready else "unavailable",
        "uptime_seconds": round(time.monotonic() - start_time, 2),
        "model_version": version,
        "model_loaded": is_ready,
    }), 200 if is_ready else 503


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not request.is_json:
            return jsonify({
                "error": "Request must contain JSON."
            }), 400

        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Expected a JSON object."
            }), 400

        # The assignment requires a 7-day forecast by default.
        days = payload.get("forecast_days", 7)

        if type(days) is not int or not 1 <= days <= 7:
            return jsonify({
                "error": "forecast_days must be an integer from 1 to 7."
            }), 400

        with model_lock:
            if model is None or history is None:
                return jsonify({
                    "error": "Forecasting model is not available."
                }), 503

            current_model = model
            current_history = history.copy()
            current_version = metadata.get("model_version")

        # Optional historical closing-price array.
        custom_history = payload.get("historical_prices")

        if custom_history is not None:
            if not isinstance(custom_history, list):
                return jsonify({
                    "error": "historical_prices must be an array."
                }), 400

            if len(custom_history) < 30:
                return jsonify({
                    "error": "At least 30 historical prices required."
                }), 400

            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not np.isfinite(v)
                or v <= 0
                for v in custom_history
            ):
                return jsonify({
                    "error": "Historical prices must be positive, finite numbers."
                }), 400

            prices = np.asarray(custom_history, dtype=float)

            if not np.isfinite(prices).all():
                return jsonify({
                    "error": "Historical prices are outside the supported range."
                }), 400

            last_date_str = payload.get("last_date")

            if not isinstance(last_date_str, str):
                return jsonify({
                    "error": "last_date is required with historical_prices."
                }), 400

            try:
                last_date = pd.Timestamp(last_date_str)

                if (
                    last_date.tzinfo is not None
                    or last_date.strftime("%Y-%m-%d")
                    != last_date_str
                ):
                    raise ValueError()

            except (ValueError, TypeError):
                return jsonify({
                    "error": "last_date must be YYYY-MM-DD."
                }), 400

        else:
            if "last_date" in payload:
                return jsonify({
                    "error": "last_date requires historical_prices."
                }), 400

            prices = current_history["Close"].to_numpy(
                dtype=float
            )

            last_date = pd.Timestamp(
                current_history["Date"].iloc[-1]
            )

        predictions = recursive_forecast(
            current_model, prices, days
        )

        results = []

        for i, price in enumerate(predictions, start=1):
            forecast_date = last_date + timedelta(days=i)

            results.append({
                "date": forecast_date.strftime("%Y-%m-%d"),
                "predicted_close": round(float(price), 2),
            })

        return jsonify({
            "model_version": current_version,
            "forecast_days": days,
            "predictions": results,
        }), 200

    except Exception:
        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "An internal prediction error occurred."
        }), 500


@app.route("/metrics", methods=["GET"])
def get_metrics():
    with model_lock:
        if model is None:
            return jsonify({
                "error": "Model metrics are unavailable."
            }), 503

        result = {
            "model_version": metadata.get("model_version"),
            "model_type": metadata.get("model_type"),
            "validation_metrics": metadata.get(
                "validation_metrics", {}
            ),
            "baseline_metrics": metadata.get(
                "baseline_metrics", {}
            ),
        }

    return jsonify(result), 200


@app.route("/reload", methods=["POST"])
def reload_model():
    # Do not expose an unauthenticated model-reload endpoint.
    expected_token = os.environ.get("MODEL_RELOAD_TOKEN")

    if not expected_token:
        return jsonify({
            "error": "Model reload is not configured."
        }), 503

    from hmac import compare_digest

    supplied_token = request.headers.get(
        "X-Reload-Token", ""
    )

    if not compare_digest(supplied_token, expected_token):
        return jsonify({
            "error": "Unauthorized."
        }), 401

    try:
        load_artifacts()

        return jsonify({
            "status": "reloaded",
            "model_version": metadata.get("model_version"),
        }), 200

    except Exception:
        app.logger.exception("Model reload failed")

        return jsonify({
            "error": "Model reload failed."
        }), 500


# Load the existing saved model when the service starts.
try:
    load_artifacts()
    print("Bitcoin forecasting model loaded successfully!")

except Exception:
    app.logger.exception("Initial model loading failed")


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
