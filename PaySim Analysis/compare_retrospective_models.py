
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

TRAIN_FILE = DATA_DIR / "paysim_train_retrospective.csv.gz"
VALIDATION_FILE = DATA_DIR / "paysim_validation_retrospective.csv.gz"

TARGET = "isFraud"
RANDOM_STATE = 42
SAMPLE_SIZE = 500_000

PRE_TRANSACTION_FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

RETROSPECTIVE_FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]


def load_data():

    print("Loading retrospective partitions...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)

    return train, validation


def sample_training_data(train):

    print("\nCreating common training sample...")

    sampled = (
        train.groupby(TARGET, group_keys=False)
        .sample(
            frac=SAMPLE_SIZE / len(train),
            random_state=RANDOM_STATE
        )
    )

    sampled = sampled.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("Sample size:", len(sampled))
    print("Fraud cases:", int(sampled[TARGET].sum()))

    return sampled


def train_and_evaluate(train, validation, features, model_name):

    print("\n" + "=" * 75)
    print("MODEL:", model_name)
    print("=" * 75)

    X_train = train[features].copy()
    y_train = train[TARGET]

    X_validation = validation[features].copy()
    y_validation = validation[TARGET]

    X_train = pd.get_dummies(
        X_train,
        columns=["type"],
        dtype=int
    )

    X_validation = pd.get_dummies(
        X_validation,
        columns=["type"],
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
        "feature_count": len(features),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "training_time_seconds": round(training_time, 2),
        "PR_AUC": average_precision_score(
            y_validation, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y_validation, probabilities
        ),
        "precision": precision_score(
            y_validation, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_validation, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_validation, predictions, zero_division=0
        ),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn)
    }

    for key, value in results.items():
        print(f"{key}: {value}")

    return results


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train, validation = load_data()

    sampled_train = sample_training_data(train)

    results = []

    results.append(
        train_and_evaluate(
            sampled_train,
            validation,
            PRE_TRANSACTION_FEATURES,
            "Pre-transaction Random Forest"
        )
    )

    results.append(
        train_and_evaluate(
            sampled_train,
            validation,
            RETROSPECTIVE_FEATURES,
            "Retrospective Random Forest"
        )
    )

    results_df = pd.DataFrame(results)

    output_file = (
        REPORT_DIR / "08_retrospective_comparison.csv"
    )

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print(
        results_df[
            [
                "model",
                "PR_AUC",
                "ROC_AUC",
                "precision",
                "recall",
                "F1",
                "FP",
                "FN"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
