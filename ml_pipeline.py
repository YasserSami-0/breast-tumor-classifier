"""Train and evaluate a classifier that predicts whether a breast tumor is malignant.

Dataset: scikit-learn's bundled Wisconsin Diagnostic Breast Cancer data
(569 samples, 30 cell-nucleus measurements, binary target). We use the 8 "mean"
measurements so the web form stays short and every input is understandable.

Run:  python3 ml_pipeline.py   -> writes artifacts/model.joblib, meta.json, report.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
THRESHOLD = 0.5
OUT = Path(__file__).parent / "artifacts"
FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity", "mean symmetry",
]


def load_dataset():
    raw = load_breast_cancer(as_frame=True).frame
    df = raw[FEATURES].copy()
    # sklearn encodes 0 = malignant. Flip so 1 = malignant, the positive class.
    df["malignant"] = 1 - raw["target"]
    return df


def profile_dataset(df):
    X = df[FEATURES]
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    outliers = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()
    counts = df["malignant"].value_counts()
    return {
        "rows": int(len(df)),
        "features": len(FEATURES),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {"benign (0)": int(counts[0]), "malignant (1)": int(counts[1])},
        "minority_share": round(float(counts.min() / counts.sum()), 3),
        "iqr_outliers_per_feature": {f: int(outliers[f]) for f in FEATURES},
        "feature_summary": X.describe().round(3).to_dict(),
    }


def make_pipeline(model):
    # Imputer and scaler are inside the pipeline, so they are re-fitted on each
    # training fold only. Validation data never influences preprocessing.
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def candidate_models():
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }


def classification_metrics(y_true, proba, threshold=THRESHOLD):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_auc_ci(y_true, proba, n=1000):
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y_true), np.asarray(proba)
    scores = []
    while len(scores) < n:
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        scores.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def main():
    OUT.mkdir(exist_ok=True)
    df = load_dataset()
    report = {"dataset": profile_dataset(df)}

    X, y = df[FEATURES], df["malignant"]

    # Split BEFORE any fitting. The test set is used once, for the final report.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # Model selection uses 5-fold CV on the training split only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"}
    cv_summary = {}
    for name, model in candidate_models().items():
        res = cross_validate(make_pipeline(model), X_train, y_train, cv=cv, scoring=scoring)
        cv_summary[name] = {
            m: {"mean": round(float(res[f"test_{m}"].mean()), 3),
                "std": round(float(res[f"test_{m}"].std()), 3)}
            for m in scoring
        }
    report["cv_on_train"] = cv_summary

    # Pick the best real model by CV ROC-AUC, excluding the baseline. Test data is not used here.
    best_name = max(
        (n for n in cv_summary if n != "majority_baseline"),
        key=lambda n: cv_summary[n]["roc_auc"]["mean"],
    )
    report["selected_model"] = best_name

    # Refit every candidate on the full training split and evaluate once on the test split.
    test_results, fitted = {}, {}
    for name, model in candidate_models().items():
        pipe = make_pipeline(model).fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        test_results[name] = classification_metrics(y_test, proba)
        fitted[name] = (pipe, proba)

    final_pipe, final_proba = fitted[best_name]
    test_results[best_name]["roc_auc_95ci_bootstrap"] = bootstrap_auc_ci(y_test, final_proba)
    report["test_results"] = test_results

    # Leakage check: the scaler's statistics must match a scaler fitted on the training split alone.
    imputed_train = SimpleImputer(strategy="median").fit(X_train).transform(X_train)
    reference_scaler = StandardScaler().fit(imputed_train)
    assert np.allclose(final_pipe.named_steps["scale"].mean_, reference_scaler.mean_)
    assert np.allclose(final_pipe.named_steps["scale"].scale_, reference_scaler.scale_)
    report["leakage_check"] = "imputer and scaler fitted on training split only (asserted)"

    # Global importance (permutation on test set, ROC-AUC drop). Reporting only; not used for selection.
    perm = permutation_importance(
        final_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED
    )
    importances = sorted(zip(FEATURES, perm.importances_mean), key=lambda t: -t[1])
    report["feature_importance_permutation"] = {f: round(float(v), 4) for f, v in importances}

    # Per-feature ranges and stats used by the web form for validation and explanations.
    ranges = {
        f: {
            "min": float(X[f].min()), "max": float(X[f].max()),
            "median": float(X[f].median()), "mean": float(X[f].mean()),
            "std": float(X[f].std()),
        }
        for f in FEATURES
    }
    meta = {
        "features": FEATURES,
        "ranges": ranges,
        "threshold": THRESHOLD,
        "selected_model": best_name,
        "positive_class": "malignant",
    }

    joblib.dump(final_pipe, OUT / "model.joblib")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    (OUT / "report.json").write_text(json.dumps(report, indent=2))

    print("Selected model:", best_name)
    for name, m in test_results.items():
        print(f"{name:24s} test ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
              f"F1={m['f1']:.3f}  recall={m['recall']:.3f}")


if __name__ == "__main__":
    main()
