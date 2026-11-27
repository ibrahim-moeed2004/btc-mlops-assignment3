from pathlib import Path
from datetime import datetime, timezone, timedelta

import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_FILE = RAW_DIR / "btc_usd_daily.csv"


def fetch_bitcoin_data():
    print("Fetching historical Bitcoin price data...")

    end_date = (
        datetime.now(timezone.utc).date()
        + timedelta(days=1)
    ).isoformat()

    data = yf.download(
        "BTC-USD",
        start="2018-01-01",
        end=end_date,
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        progress=False,
    )

    if data.empty:
        raise ValueError("No Bitcoin data was downloaded.")

    columns = ["Open", "High", "Low", "Close", "Volume"]
    data = data[columns].copy()

    data.index = pd.to_datetime(data.index, utc=True)
    data.index.name = "Date"
    data = data.sort_index()

    # Exclude the current unfinished trading day.
    today_utc = pd.Timestamp.now(tz="UTC").normalize()
    data = data[data.index < today_utc]

    # Remove missing and duplicate records.
    data = data.dropna(subset=columns)
    data = data[~data.index.duplicated(keep="last")]

    if data.empty:
        raise ValueError("No valid completed daily records found.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_FILE)

    print("\nBitcoin data downloaded successfully!")
    print(f"Total records: {len(data)}")
    print(f"Starting date: {data.index.min().date()}")
    print(f"Ending date: {data.index.max().date()}")

    print("\nFirst 5 rows:")
    print(data.head())

    print("\nLast 5 rows:")
    print(data.tail())

    print("\nMissing values:")
    print(data.isnull().sum())

    print(f"\nDataset saved to: {OUTPUT_FILE}")

    return data


if __name__ == "__main__":
    fetch_bitcoin_data()
