import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

BASE = Path("data/paysim/processed")
OUTPUT = Path("PaySim Analysis/reports")
MODELS = Path("PaySim Analysis/models")

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

TARGET = "isFraud"

NUMERIC = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

CATEGORICAL = ["type"]

def load_partition(name):
    path = BASE / f"paysim_{name}.csv.gz"

    df = pd.read_csv(
        path,
        compression="gzip",
        dtype={"type": "category", TARGET: "int8"}
    )

    X = df[FEATURES]
    y = df[TARGET]

    return X, y


def make_preprocessor():
    numeric_pipeline = Pipeline([
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        ("scaler", StandardScaler())
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL
        )
    ])


def evaluate_model(name, model, X_val, y_val):
    start = time.time()

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "model": name,
        "validation_transactions": int(len(y_val)),
        "validation_fraud_cases": int(y_val.sum()),
        "validation_fraud_rate_pct": float(y_val.mean() * 100),
        "threshold": 0.5,
        "pr_auc": float(average_precision_score(y_val, probabilities)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "precision": float(precision_score(
            y_val, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_val, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            y_val, predictions, zero_division=0
        )),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "evaluation_seconds": round(time.time() - start, 2)
    }

    return results


print("=" * 85)
print("PAYSIM SUPERVISED BASELINE TRAINING")
print("=" * 85)

print("\nLoading chronological training and validation partitions...")

X_train, y_train = load_partition("train")
X_val, y_val = load_partition("validation")

print("\nTraining shape:", X_train.shape)
print("Training fraud cases:", int(y_train.sum()))
print("Training fraud prevalence:", round(y_train.mean() * 100, 6), "%")

print("\nValidation shape:", X_val.shape)
print("Validation fraud cases:", int(y_val.sum()))
print("Validation fraud prevalence:", round(y_val.mean() * 100, 6), "%")

results = []

# ---------------------------------------------------------
# MODEL 1: LOGISTIC CLASSIFIER USING SGD
# ---------------------------------------------------------

print("\n" + "=" * 85)
print("MODEL 1: LOGISTIC CLASSIFIER (SGD)")
print("=" * 85)

logistic_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    (
        "classifier",
        SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.0001,
            class_weight="balanced",
            max_iter=20,
            tol=0.001,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])

start = time.time()

logistic_model.fit(X_train, y_train)

print("Training seconds:", round(time.time() - start, 2))

joblib.dump(
    logistic_model,
    MODELS / "paysim_logistic_sgd.joblib",
    compress=3
)

logistic_results = evaluate_model(
    "Logistic classifier (SGD)",
    logistic_model,
    X_val,
    y_val
)

results.append(logistic_results)

print("\nLogistic classifier results:")
print(json.dumps(logistic_results, indent=2))

# ---------------------------------------------------------
# MODEL 2: RANDOM FOREST
# ---------------------------------------------------------

print("\n" + "=" * 85)
print("MODEL 2: RANDOM FOREST")
print("=" * 85)

# Sample approximately 500,000 observations while preserving
# the training partition's class proportions.
sample_size = min(500_000, len(X_train))

rf_sample = X_train.copy()
rf_sample[TARGET] = y_train.values

rf_data = rf_sample.groupby(TARGET, observed=True).sample(
    frac=sample_size / len(rf_sample),
    random_state=RANDOM_STATE
)

X_rf = rf_data[FEATURES]
y_rf = rf_data[TARGET]

print("Random Forest sample:", X_rf.shape)
print("Sample fraud cases:", int(y_rf.sum()))
print("Sample fraud prevalence:", round(y_rf.mean() * 100, 6), "%")

rf_model = Pipeline([
    ("preprocessor", make_preprocessor()),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])

start = time.time()

rf_model.fit(X_rf, y_rf)

print("Training seconds:", round(time.time() - start, 2))

joblib.dump(
    rf_model,
    MODELS / "paysim_random_forest.joblib",
    compress=3
)

rf_results = evaluate_model(
    "Random Forest",
    rf_model,
    X_val,
    y_val
)

results.append(rf_results)

print("\nRandom Forest results:")
print(json.dumps(rf_results, indent=2))

# ---------------------------------------------------------
# SAVE VALIDATION RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "06_baseline_validation_metrics.csv",
    index=False
)

print("\n" + "=" * 85)
print("BASELINE TRAINING COMPLETE")
print("=" * 85)

print(results_df.to_string(index=False))

print("\nMetrics saved:")
print(OUTPUT / "06_baseline_validation_metrics.csv")

print("\nModels saved locally:")
print(MODELS)
