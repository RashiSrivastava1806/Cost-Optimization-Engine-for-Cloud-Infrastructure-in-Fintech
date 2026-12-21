
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "paysim" / "processed"
REPORT_DIR = Path(__file__).resolve().parent / "reports"

TRAIN_FILE = DATA_DIR / "paysim_train.csv.gz"
VALIDATION_FILE = DATA_DIR / "paysim_validation.csv.gz"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 500_000

TARGET = "isFraud"

ALL_FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

FEATURES_WITHOUT_STEP = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]


def load_data():

    print("Loading training and validation data...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)

    return train, validation


def sample_training_data(train):

    print("\nSampling training data...")

    sampled = (
        train.groupby(TARGET, group_keys=False)
        .sample(
            n=None,
            frac=SAMPLE_SIZE / len(train),
            random_state=RANDOM_STATE
        )
    )

    print("Sampled rows:", len(sampled))
    print("Fraud cases:", int(sampled[TARGET].sum()))
    print(
        "Fraud prevalence:",
        round(sampled[TARGET].mean() * 100, 6),
        "%"
    )

    return sampled


def train_and_evaluate(train, validation, features, model_name):

    print("\n" + "=" * 80)
    print("MODEL:", model_name)
    print("=" * 80)

    X_train = train[features].copy()
    y_train = train[TARGET]

    X_validation = validation[features].copy()
    y_validation = validation[TARGET]

    categorical_columns = ["type"]

    X_train = pd.get_dummies(
        X_train,
        columns=categorical_columns,
        dtype=int
    )

    X_validation = pd.get_dummies(
        X_validation,
        columns=categorical_columns,
        dtype=int
    )

    X_validation = X_validation.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    start = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start

    probabilities = model.predict_proba(X_validation)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    results = {
        "model": model_name,
        "features": len(features),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "training_time_seconds": round(training_time, 2),
        "PR_AUC": average_precision_score(
            y_validation,
            probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_validation,
            probabilities
        ),
        "precision": precision_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_validation,
            predictions,
            zero_division=0
        ),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    }

    print("\nResults:")

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


def temporal_distribution_analysis(train, validation):

    print("\nAnalysing temporal distribution...")

    train_stats = {
        "partition": "train",
        "transactions": len(train),
        "fraud_cases": int(train[TARGET].sum()),
        "fraud_prevalence_pct": train[TARGET].mean() * 100,
        "start_step": int(train["step"].min()),
        "end_step": int(train["step"].max())
    }

    validation_stats = {
        "partition": "validation",
        "transactions": len(validation),
        "fraud_cases": int(validation[TARGET].sum()),
        "fraud_prevalence_pct": validation[TARGET].mean() * 100,
        "start_step": int(validation["step"].min()),
        "end_step": int(validation["step"].max())
    }

    distribution = pd.DataFrame([
        train_stats,
        validation_stats
    ])

    print(distribution.to_string(index=False))

    distribution.to_csv(
        REPORT_DIR / "08_temporal_distribution.csv",
        index=False
    )

    return distribution


def main():

    train, validation = load_data()

    sampled_train = sample_training_data(train)

    results = []

    results.append(
        train_and_evaluate(
            sampled_train,
            validation,
            ALL_FEATURES,
            "Random Forest - With Step"
        )
    )

    results.append(
        train_and_evaluate(
            sampled_train,
            validation,
            FEATURES_WITHOUT_STEP,
            "Random Forest - Without Step"
        )
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "08_feature_ablation_results.csv",
        index=False
    )

    temporal_distribution_analysis(train, validation)

    print("\n" + "=" * 80)
    print("FEATURE ABLATION COMPARISON")
    print("=" * 80)

    print(
        results_df[
            [
                "model",
                "PR_AUC",
                "ROC_AUC",
                "precision",
                "recall",
                "F1"
            ]
        ].to_string(index=False)
    )

    print("\nReports saved successfully.")


if __name__ == "__main__":
    main()
