import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "raw" / "btc_usd_daily.csv"
MODEL_DIR = Path(os.environ.get("BTC_MODEL_DIR", str(BASE_DIR / "models")))

MODEL_FILE = MODEL_DIR / "btc_xgb_model.json"
METRICS_FILE = MODEL_DIR / "metrics.json"
HISTORY_FILE = MODEL_DIR / "btc_history.csv"
FORECAST_FILE = MODEL_DIR / "forecast.csv"
VALIDATION_FILE = MODEL_DIR / "validation.csv"

FORECAST_DAYS = 7

FEATURE_NAMES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "ma_7",
    "ma_30",
    "std_7",
    "return_7",
]


def load_data():
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    data["Date"] = pd.to_datetime(data["Date"], utc=True)
    data = data.sort_values("Date").drop_duplicates("Date")

    if data[["Date", "Close"]].isnull().any().any():
        raise ValueError("Dataset contains missing dates or prices.")

    if (data["Close"] <= 0).any():
        raise ValueError("Closing prices must be positive.")

    if len(data) < 100:
        raise ValueError("Not enough historical data.")

    gaps = data["Date"].diff().dropna()

    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("Historical dataset has missing days.")

    return data.reset_index(drop=True)


def make_features(history):
    """Features use only closing prices already known."""
    prices = np.asarray(history, dtype=float)

    if len(prices) < 30:
        raise ValueError("At least 30 historical prices are required.")

    features = [
        prices[-1],
        prices[-7],
        prices[-14],
        prices[-30],
        np.mean(prices[-7:]),
        np.mean(prices[-30:]),
        np.std(prices[-7:]),
        prices[-1] / prices[-8] - 1,
    ]

    return np.asarray(features, dtype=float)


def prepare_training_data(prices):
    x, y = [], []

    # 30 past days are required for each training example.
    for i in range(30, len(prices)):
        x.append(make_features(prices[:i]))
        y.append(prices[i])

    return np.asarray(x), np.asarray(y)


def create_model():
    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        tree_method="hist",
        n_jobs=4,
    )


def recursive_forecast(model, history, days=7):
    """Forecast multiple days without using future actual prices."""
    prices = list(np.asarray(history, dtype=float))
    predictions = []

    for _ in range(days):
        features = make_features(prices).reshape(1, -1)
        prediction = float(model.predict(features)[0])

        # BTC prices cannot be negative.
        prediction = max(prediction, 0.0)

        predictions.append(prediction)
        prices.append(prediction)

    return predictions


def evaluate_predictions(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(mean_absolute_percentage_error(actual, predicted) * 100),
    }


def train_and_evaluate():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    prices = data["Close"].to_numpy(dtype=float)

    # Chronological holdout: latest 7 actual days.
    train_prices = prices[:-FORECAST_DAYS]
    test_prices = prices[-FORECAST_DAYS:]

    print("Training records:", len(train_prices))
    print("Validation records:", len(test_prices))

    x_train, y_train = prepare_training_data(train_prices)

    # Train on historical data excluding the final 7 days.
    validation_model = create_model()
    validation_model.fit(x_train, y_train)

    # Predict the withheld days recursively.
    validation_predictions = recursive_forecast(
        validation_model,
        train_prices,
        FORECAST_DAYS,
    )

    metrics = evaluate_predictions(
        test_prices,
        validation_predictions,
    )

    # Baseline: assume the last observed price stays unchanged.
    baseline_predictions = [float(train_prices[-1])] * FORECAST_DAYS

    baseline_metrics = evaluate_predictions(
        test_prices,
        baseline_predictions,
    )

    print("\n--- XGBoost Validation Results ---")
    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\n--- Naive Baseline Results ---")
    for name, value in baseline_metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    validation = pd.DataFrame(
        {
            "Date": data["Date"]
            .iloc[-FORECAST_DAYS:]
            .dt.strftime("%Y-%m-%d")
            .to_numpy(),
            "Actual_Close": test_prices,
            "XGBoost_Predicted": validation_predictions,
            "Baseline_Predicted": baseline_predictions,
        }
    )

    validation.to_csv(VALIDATION_FILE, index=False)

    # Retrain on all completed historical observations.
    x_full, y_full = prepare_training_data(prices)

    final_model = create_model()
    final_model.fit(x_full, y_full)

    final_model.save_model(str(MODEL_FILE))

    # Save history so the Flask API can forecast recursively.
    data.to_csv(HISTORY_FILE, index=False)

    future_predictions = recursive_forecast(
        final_model,
        prices,
        FORECAST_DAYS,
    )

    last_date = data["Date"].iloc[-1]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=FORECAST_DAYS,
        freq="D",
    )

    forecast = pd.DataFrame(
        {
            "Date": future_dates.strftime("%Y-%m-%d"),
            "Predicted_Close": future_predictions,
        }
    )

    forecast.to_csv(FORECAST_FILE, index=False)

    # Store model metadata and validation performance.
    model_metadata = {
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model_type": "XGBoost",
        "last_training_date": str(last_date.date()),
        "forecast_days": FORECAST_DAYS,
        "validation_metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "features": FEATURE_NAMES,
        "validation_window": 7,
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=4)

    print("\n--- Next 7-Day Bitcoin Forecast ---")
    print(forecast.to_string(index=False))

    print("\n--- Saved Artifacts ---")
    print(MODEL_FILE)
    print(METRICS_FILE)
    print(HISTORY_FILE)
    print(FORECAST_FILE)
    print(VALIDATION_FILE)

    return model_metadata


if __name__ == "__main__":
    train_and_evaluate()
