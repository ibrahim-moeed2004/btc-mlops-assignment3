from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Model, Output


@dsl.component(
    base_image="python:3.13-slim",
    packages_to_install=[
        "pandas",
        "yfinance==1.8.0",
    ],
)
def fetch_btc_data(raw_data: Output[Dataset]):
    import pandas as pd
    import yfinance as yf

    data = yf.download(
        "BTC-USD",
        start="2018-01-01",
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("Bitcoin download returned no data.")

    columns = ["Open", "High", "Low", "Close", "Volume"]
    data = data[columns].copy()
    data.index = pd.to_datetime(data.index, utc=True)
    data.index.name = "Date"

    today = pd.Timestamp.now(tz="UTC").normalize()
    data = data[data.index < today]

    data = data.dropna(subset=columns)
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    if len(data) < 100:
        raise ValueError("Insufficient historical records.")

    data.to_csv(raw_data.path)
    print(f"Fetched {len(data)} Bitcoin records")


@dsl.component(
    base_image="python:3.13-slim",
    packages_to_install=["pandas", "numpy"],
)
def preprocess_btc_data(
    raw_data: Input[Dataset],
    processed_data: Output[Dataset],
):
    import pandas as pd

    data = pd.read_csv(raw_data.path, parse_dates=["Date"])
    data["Date"] = pd.to_datetime(data["Date"], utc=True)
    data = data.sort_values("Date").drop_duplicates("Date")

    if data["Close"].isna().any() or (data["Close"] <= 0).any():
        raise ValueError("Invalid closing prices.")

    if not (data["Date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Historical data contains missing days.")

    data["ma_7"] = data["Close"].rolling(7).mean()
    data["ma_30"] = data["Close"].rolling(30).mean()
    data["volatility_7"] = data["Close"].rolling(7).std()

    data.to_csv(processed_data.path, index=False)
    print(f"Preprocessed {len(data)} records")


@dsl.component(
    base_image="python:3.13-slim",
    packages_to_install=[
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost==3.4.1",
    ],
)
def train_btc_model(
    processed_data: Input[Dataset],
    candidate_model: Output[Model],
    evaluation_data: Output[Dataset],
):
    import json

    import numpy as np
    import pandas as pd
    from xgboost import XGBRegressor

    data = pd.read_csv(processed_data.path)
    prices = data["Close"].to_numpy(dtype=float)

    def make_features(history):
        p = np.asarray(history, dtype=float)
        return [
            p[-1],
            p[-7],
            p[-14],
            p[-30],
            float(np.mean(p[-7:])),
            float(np.mean(p[-30:])),
            float(np.std(p[-7:])),
            float(p[-1] / p[-8] - 1),
        ]

    def build_training_set(values):
        x, y = [], []
        for i in range(30, len(values)):
            x.append(make_features(values[:i]))
            y.append(values[i])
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

    def forecast(model, history, days=7):
        values = list(history)
        predictions = []
        for _ in range(days):
            prediction = max(
                float(
                    model.predict(np.asarray(make_features(values)).reshape(1, -1))[0]
                ),
                0.0,
            )
            predictions.append(prediction)
            values.append(prediction)
        return predictions

    if len(prices) < 100:
        raise ValueError("Insufficient data for training.")

    training_prices = prices[:-7]
    actual = prices[-7:]

    x_train, y_train = build_training_set(training_prices)
    validation_model = create_model()
    validation_model.fit(x_train, y_train)

    predictions = forecast(validation_model, training_prices)
    baseline = [float(training_prices[-1])] * 7

    evaluation = {
        "actual": actual.tolist(),
        "predicted": predictions,
        "baseline": baseline,
    }

    with open(evaluation_data.path, "w", encoding="utf-8") as file:
        json.dump(evaluation, file)

    x_full, y_full = build_training_set(prices)
    final_model = create_model()
    final_model.fit(x_full, y_full)
    final_model.save_model(candidate_model.path)

    candidate_model.metadata["last_training_date"] = str(data["Date"].iloc[-1])
    candidate_model.metadata["training_records"] = len(prices)

    print("Candidate XGBoost model trained")


@dsl.component(
    base_image="python:3.13-slim",
    packages_to_install=["numpy"],
)
def evaluate_btc_model(
    evaluation_data: Input[Dataset],
) -> bool:
    import json

    import numpy as np

    with open(evaluation_data.path, encoding="utf-8") as file:
        data = json.load(file)

    actual = np.asarray(data["actual"], dtype=float)
    predicted = np.asarray(data["predicted"], dtype=float)
    baseline = np.asarray(data["baseline"], dtype=float)

    model_mae = float(np.mean(np.abs(actual - predicted)))
    baseline_mae = float(np.mean(np.abs(actual - baseline)))

    approved = bool(
        np.isfinite(model_mae)
        and np.isfinite(baseline_mae)
        and model_mae <= baseline_mae
    )

    print(f"XGBoost MAE: {model_mae:.4f}")
    print(f"Baseline MAE: {baseline_mae:.4f}")
    print(f"Decision: {'APPROVED' if approved else 'REJECTED'}")

    return approved


@dsl.component(base_image="python:3.13-slim")
def register_btc_model(
    candidate_model: Input[Model],
    registered_model: Output[Model],
):
    import shutil

    shutil.copyfile(
        candidate_model.path,
        registered_model.path,
    )

    registered_model.metadata["registration_status"] = "approved"
    registered_model.metadata["source"] = "btc_forecast_kubeflow"

    print("Approved model registered as a Kubeflow artifact")


@dsl.pipeline(
    name="btc-forecast-kubeflow",
    description="Bitcoin forecasting, evaluation, and conditional registration",
)
def btc_forecast_kubeflow():
    fetched = fetch_btc_data()

    processed = preprocess_btc_data(raw_data=fetched.outputs["raw_data"])

    trained = train_btc_model(processed_data=processed.outputs["processed_data"])

    evaluated = evaluate_btc_model(evaluation_data=trained.outputs["evaluation_data"])

    with dsl.If(evaluated.output == True, name="model-approved"):  # noqa: E712
        register_btc_model(candidate_model=trained.outputs["candidate_model"])


if __name__ == "__main__":
    output_path = Path(__file__).with_name("btc_kfp_pipeline.yaml")

    compiler.Compiler().compile(
        pipeline_func=btc_forecast_kubeflow,
        package_path=str(output_path),
    )

    print(f"Kubeflow pipeline compiled: {output_path}")
