"""Train, tune, evaluate and export the two models. No synthetic evaluation."""
import argparse
import json
import time
import platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report, roc_auc_score)
from .data import (DATA_PATH, ARTIFACTS, SOURCE, SEED, CLASSES, NUMERIC,
                   FEATURES, TARGET, load_raw, prepare, split_data, sha256)


def preprocessor():
    return ColumnTransformer([
        ("medium", TfidfVectorizer(ngram_range=(1, 2), max_features=450,
                    min_df=3, sublinear_tf=True, dtype=np.float32), "Medium"),
        ("nationality", OneHotEncoder(handle_unknown="ignore", min_frequency=30,
                                      dtype=np.float32), ["Nationality"]),
        ("numeric", SimpleImputer(strategy="median", add_indicator=True,
                                  keep_empty_features=True), NUMERIC),
    ], sparse_threshold=1.0)


def metric(y, pred, probabilities=None):
    out = {"accuracy": accuracy_score(y, pred),
           "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
           "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
           "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
           "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0)}
    if probabilities is not None:
        out["roc_auc_macro_ovr"] = roc_auc_score(y, probabilities, average="macro", multi_class="ovr")
    return {k: float(v) for k, v in out.items()}


def fit_experiment(df, audit, path=DATA_PATH, out=ARTIFACTS, jobs=4, quick=False):
    from xgboost import XGBClassifier
    import xgboost
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    enc = LabelEncoder().fit(y_train)
    yt, yv, ys = [enc.transform(y) for y in (y_train, y_val, y_test)]
    prep = preprocessor()
    a = prep.fit_transform(X_train).astype(np.float32)
    b = prep.transform(X_val).astype(np.float32)
    # Holdout test is untouched during tuning.
    c = prep.transform(X_test).astype(np.float32)
    search = {
        "Random Forest": [
            {"n_estimators": 75, "max_depth": 14, "min_samples_leaf": 3},
            {"n_estimators": 110, "max_depth": 22, "min_samples_leaf": 2}],
        "XGBoost": [
            {"n_estimators": 100, "max_depth": 4, "learning_rate": .12},
            {"n_estimators": 160, "max_depth": 6, "learning_rate": .10}],
    }
    if quick:
        search = {k: v[:1] for k, v in search.items()}
    tuning, models, selected = [], {}, {}
    for name, configs in search.items():
        best = -1
        for params in configs:
            if name == "Random Forest":
                m = RandomForestClassifier(**params, random_state=SEED, n_jobs=jobs,
                                           class_weight="balanced_subsample", max_features="sqrt")
            else:
                m = XGBClassifier(**params, random_state=SEED, n_jobs=jobs,
                    objective="multi:softprob", num_class=len(enc.classes_), tree_method="hist",
                    eval_metric="mlogloss", subsample=.85, colsample_bytree=.85)
            start = time.perf_counter()
            m.fit(a, yt)
            elapsed = time.perf_counter() - start
            val = metric(yv, m.predict(b))
            row = {"model": name, "params": params, "seconds": round(elapsed, 2), **val}
            tuning.append(row)
            print(name, params, "val macro F1:", round(val["f1_macro"], 4), flush=True)
            if val["f1_macro"] > best:
                best = val["f1_macro"]
                models[name] = m
                selected[name] = row
    winner = max(selected, key=lambda k: selected[k]["f1_macro"])
    results, confusions, reports, samples = {}, {}, {}, {}
    for name, m in models.items():
        pred = m.predict(c)
        proba = m.predict_proba(c)
        results[name] = metric(ys, pred, proba)
        confusions[name] = confusion_matrix(ys, pred, labels=range(len(enc.classes_))).tolist()
        reports[name] = classification_report(ys, pred, labels=range(len(enc.classes_)),
            target_names=enc.classes_, output_dict=True, zero_division=0)
        print(name, "test metrics:", results[name], flush=True)
        stem = "random_forest" if name == "Random Forest" else "xgboost"
        joblib.dump(m, out / f"{stem}.joblib", compress=3)
    majority = np.bincount(yt).argmax()
    baseline = metric(ys, np.full_like(ys, majority))
    bundle = {"preprocessor": prep, "encoder": enc, "features": FEATURES}
    joblib.dump(bundle, out / "preprocessor.joblib", compress=3)
    # Save held-out observations as examples; predictions were never used for tuning.
    sample = X_test.copy()
    sample.insert(0, "Actual", y_test.to_numpy())
    sample = sample.groupby("Actual", group_keys=False).head(3)
    sample.to_csv(out / "holdout_examples.csv", index=False)
    metadata = {"source": SOURCE, "data_sha256": sha256(path), "seed": SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(), "audit": audit,
        "split": {"train": len(yt), "validation": len(yv), "test": len(ys)},
        "classes": enc.classes_.tolist(), "selection_metric": "validation macro F1",
        "best_model": winner, "quick_mode": quick, "tuning": tuning,
        "selected": selected, "baseline": baseline, "results": results,
        "confusion_matrices": confusions, "classification_reports": reports,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "joblib": joblib.__version__},
        "nationalities": X_train.Nationality.value_counts().head(50).index.tolist()}
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(results).T.to_csv(out / "model_comparison.csv", index_label="model")
    pd.DataFrame([{**x, "params": json.dumps(x["params"])} for x in tuning]).to_csv(out/"training_log.csv", index=False)
    for name, cm in confusions.items():
        stem = "random_forest" if name == "Random Forest" else "xgboost"
        pd.DataFrame(cm, index=enc.classes_, columns=enc.classes_).to_csv(out/f"confusion_{stem}.csv")
        pd.DataFrame(reports[name]).T.to_csv(out/f"report_{stem}.csv")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="Satu kandidat per model untuk smoke run")
    args = parser.parse_args()
    raw = load_raw(args.data)
    df, audit = prepare(raw)
    print("Audit:", {k:v for k,v in audit.items() if k.startswith("rows_") or k == "columns_raw"}, flush=True)
    fit_experiment(df, audit, args.data, args.out, args.jobs, args.quick)


if __name__ == "__main__":
    main()
