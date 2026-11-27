
import os
import shutil
from pathlib import Path


MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
SEED_DIR = Path("/opt/model_seed")

REQUIRED_FILES = [
    "btc_xgb_model.json",
    "metrics.json",
    "btc_history.csv",
]


def initialize_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    existing = [
        (MODEL_DIR / name).exists()
        for name in REQUIRED_FILES
    ]

    if all(existing):
        print("Existing model artifacts found.")
        return

    if any(existing):
        raise RuntimeError(
            "Model directory contains incomplete artifacts."
        )

    print("Initializing model from bundled artifacts...")

    for name in REQUIRED_FILES:
        shutil.copy2(
            SEED_DIR / name,
            MODEL_DIR / name,
        )

    print("Initial model artifacts ready.")


if __name__ == "__main__":
    initialize_model()

    os.execvp(
        "gunicorn",
        [
            "gunicorn",
            "--config",
            "app/gunicorn.conf.py",
            "app.app:app",
        ],
    )
