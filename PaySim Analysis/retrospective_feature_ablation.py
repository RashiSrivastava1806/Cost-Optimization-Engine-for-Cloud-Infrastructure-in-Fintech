
import time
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

FEATURE_SETS = {
    "Pre-transaction baseline": [
        "step", "type", "amount",
        "oldbalanceOrg", "oldbalanceDest"
    ],
    "Add newbalanceOrig": [
        "step", "type", "amount",
        "oldbalanceOrg", "oldbalanceDest",
        "newbalanceOrig"
    ],
    "Add newbalanceDest": [
        "step", "type", "amount",
        "oldbalanceOrg", "oldbalanceDest",
        "newbalanceDest"
    ],
    "Add both post-transaction balances": [
        "step", "type", "amount",
        "oldbalanceOrg", "oldbalanceDest",
        "newbalanceOrig", "newbalanceDest"
    ]
}


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print("Creating common training sample...")

    sampled = (
        train.groupby(TARGET, group_keys=False)
        .sample(
            frac=SAMPLE_SIZE / len(train),
            random_state=RANDOM_STATE
        )
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    print("Training rows:", len(sampled))
    print("Training fraud:", int(sampled[TARGET].sum()))

    results = []
    importance_records = []

    for model_name, features in FEATURE_SETS.items():

        print("\n" + "=" * 70)
        print(model_name)
        print("=" * 70)

        X_train = sampled[features].copy()
        y_train = sampled[TARGET]

        X_val = validation[features].copy()
        y_val = validation[TARGET]

        X_train = pd.get_dummies(
            X_train, columns=["type"], dtype=int
        )

        X_val = pd.get_dummies(
            X_val, columns=["type"], dtype=int
        )

        X_val = X_val.reindex(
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

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        result = {
            "model": model_name,
            "feature_count": len(features),
            "PR_AUC": average_precision_score(
                y_val, probabilities
            ),
            "ROC_AUC": roc_auc_score(
                y_val, probabilities
            ),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions, zero_division=0
            ),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "training_time_seconds": round(training_time, 2)
        }

        results.append(result)

        for feature, importance in zip(
            X_train.columns,
            model.feature_importances_
        ):
            importance_records.append({
                "model": model_name,
                "feature": feature,
                "importance": importance
            })

        print("PR-AUC:", round(result["PR_AUC"], 6))
        print("Precision:", round(result["precision"], 6))
        print("Recall:", round(result["recall"], 6))
        print("F1:", round(result["F1"], 6))
        print("False positives:", fp)
        print("False negatives:", fn)

    results_df = pd.DataFrame(results)
    importance_df = pd.DataFrame(importance_records)

    results_df.to_csv(
        REPORT_DIR / "08_retrospective_feature_ablation.csv",
        index=False
    )

    importance_df.to_csv(
        REPORT_DIR / "08_retrospective_feature_importance.csv",
        index=False
    )

    print("\nFINAL FEATURE ABLATION COMPARISON")

    print(
        results_df[
            [
                "model", "PR_AUC", "precision",
                "recall", "F1", "FP", "FN"
            ]
        ].to_string(index=False)
    )

    print("\nFEATURE IMPORTANCE BY MODEL")

    for model_name in FEATURE_SETS:

        print("\n", model_name)

        subset = importance_df[
            importance_df["model"] == model_name
        ].sort_values(
            "importance", ascending=False
        )

        print(subset.head(10).to_string(index=False))

    print("\nReports saved successfully.")


if __name__ == "__main__":
    main()
