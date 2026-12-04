from pathlib import Path
import json
import platform
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, accuracy_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

FEATURES = [f"X{i}" for i in range(1, 19)]


def split_by_company(df, seed=42):
    """Divide empresas (não linhas) em 70% treino, 15% validação e 15% teste."""
    groups = df["company_name"]
    y = df["target"]
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, hold_idx = next(first.split(df, y, groups))
    hold = df.iloc[hold_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(second.split(hold, hold["target"], hold["company_name"]))
    train, val, test = df.iloc[train_idx].copy(), hold.iloc[val_rel].copy(), hold.iloc[test_rel].copy()
    sets = [set(x.company_name) for x in (train, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Vazamento de empresas detectado entre partições.")
    for name, part in [("treino", train), ("validação", val), ("teste", test)]:
        if part.target.nunique() < 2:
            raise ValueError(f"A partição de {name} contém apenas uma classe; revise a estratégia de divisão.")
    return train, val, test


def make_preprocessor():
    return ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), FEATURES)], remainder="drop")


def build_models(seed=42):
    models = {
        "Dummy (baseline)": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, objective="binary:logistic",
            eval_metric="logloss", random_state=seed, n_jobs=-1)
    except ImportError:
        warnings.warn("XGBoost não está instalado; modelo omitido.")
    return models


def choose_threshold(y_true, probabilities):
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def metric_row(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def run_experiment(df, output_dir="models", seed=42):
    train, val, test = split_by_company(df, seed)
    X_train, y_train = train[FEATURES], train.target
    X_val, y_val = val[FEATURES], val.target
    X_test, y_test = test[FEATURES], test.target
    results, saved = {}, {}
    for name, estimator in build_models(seed).items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val, val_prob)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        results[name] = metric_row(y_test, test_prob, threshold)
        saved[name] = pipe
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, pipe in saved.items():
        slug = name.lower().replace(" ", "_").replace("ã", "a").replace("ç", "c").replace("õ", "o").replace("ó", "o").replace("ê", "e").replace("ô", "o").replace("í", "i").replace("(baseline)", "baseline")
        joblib.dump(pipe, out / f"{slug}.joblib")
    metadata = {
        "seed": seed, "split": {"train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "train_companies": int(train.company_name.nunique()), "validation_companies": int(val.company_name.nunique()),
        "test_companies": int(test.company_name.nunique())},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "positive_class": "failed (1)", "feature_columns": FEATURES, "results": results,
        "warning": "Classificação dos rótulos existentes; não representa previsão temporal de falência futura."
    }
    try:
        import xgboost
        metadata["versions"]["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    (out / "results.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata
