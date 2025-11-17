import os
import json
import pandas as pd


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def load_dataset(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    return df


def save_model(model, path):
    # joblib imported lazily by caller to keep this file light
    import joblib
    joblib.dump(model, path)


def save_metadata(metadata: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
