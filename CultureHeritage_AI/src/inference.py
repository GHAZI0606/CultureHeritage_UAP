"""Use the exact fitted preprocessing and model artifacts."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from .data import ARTIFACTS, FEATURES, NUMERIC, MEASURES, clean_medium, clean_nationality

MODEL_FILES = {"Random Forest": "random_forest.joblib", "XGBoost": "xgboost.joblib"}


def read_metrics(directory=ARTIFACTS):
    return json.loads((Path(directory)/"metrics.json").read_text(encoding="utf-8"))


def load_bundle(name, directory=ARTIFACTS):
    directory = Path(directory)
    metadata = read_metrics(directory)
    model = joblib.load(directory / MODEL_FILES[name])
    bundle = joblib.load(directory / "preprocessor.joblib")
    return metadata, bundle, model


def make_input(values):
    row = {"Medium": clean_medium(values.get("Medium", "")),
           "Nationality": clean_nationality(values.get("Nationality", ""))}
    for key in NUMERIC:
        val = values.get(key)
        if val is None or pd.isna(val) or val == "":
            row[key] = np.nan
        else:
            val = float(val)
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"{key} harus berupa angka positif.")
            if "Year" in key and not 1000 <= val <= 2099:
                raise ValueError(f"{key} harus antara 1000 dan 2099.")
            row[key] = val
    if not row["Medium"] and all(pd.isna(row[k]) for k in MEASURES):
        raise ValueError("Masukkan bahan/medium atau minimal satu ukuran fisik.")
    return pd.DataFrame([row], columns=FEATURES)


def predict(values, bundle, model):
    frame = make_input(values)
    processed = bundle["preprocessor"].transform(frame).astype(np.float32)
    proba = model.predict_proba(processed)[0]
    classes = bundle["encoder"].classes_
    scores = pd.DataFrame({"class": classes, "score": proba}).sort_values("score", ascending=False)
    return scores.reset_index(drop=True)
