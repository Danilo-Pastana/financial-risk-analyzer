from pathlib import Path
import joblib
import pandas as pd


def load_model(path: str | Path):
    return joblib.load(path)


def predict_one(model, values: dict):
    row = pd.DataFrame([{f"X{i}": values.get(f"X{i}") for i in range(1, 19)}])
    probability = float(model.predict_proba(row)[0, 1])
    return {"probability_failed": probability, "probability_alive": 1 - probability}
