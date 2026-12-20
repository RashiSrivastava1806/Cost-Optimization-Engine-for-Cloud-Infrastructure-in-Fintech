import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE = Path("data/paysim/processed")
MODELS = Path("PaySim Analysis/models")
OUTPUT = Path("PaySim Analysis/reports")

OUTPUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

TARGET = "isFraud"

print("=" * 85)
print("PAYSIM FRAUD DETECTION EVALUATION")
print("=" * 85)

# ---------------------------------------------------------
# LOAD VALIDATION DATA
# ---------------------------------------------------------

print("\nLoading validation partition...")

df = pd.read_csv(
    BASE / "paysim_validation.csv.gz",
    compression="gzip",
    dtype={"type": "category", TARGET: "int8"}
)

X_val = df[FEATURES]
y_val = df[TARGET].to_numpy()

print("Validation transactions:", len(y_val))
print("Validation fraud cases:", int(y_val.sum()))
print("Fraud prevalence:", round(y_val.mean() * 100, 6), "%")

# ---------------------------------------------------------
# LOAD TRAINED MODELS
# ---------------------------------------------------------

models = {
    "Logistic SGD": joblib.load(
        MODELS / "paysim_logistic_sgd.joblib"
    ),
    "Random Forest": joblib.load(
        MODELS / "paysim_random_forest.joblib"
    )
}

threshold_results = []
budget_results = []
ranking_results = []

thresholds = [
    0.01, 0.025, 0.05, 0.075, 0.10,
    0.15, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.80, 0.90
]

alert_budgets = [
    100, 250, 500, 1000, 2500,
    5000, 10000, 25000, 50000
]

# ---------------------------------------------------------
# EVALUATE EACH MODEL
# ---------------------------------------------------------

for name, model in models.items():

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    start = time.time()

    probabilities = model.predict_proba(X_val)[:, 1]

    print("Prediction time:", round(time.time() - start, 2), "seconds")

    pr_auc = average_precision_score(y_val, probabilities)
    roc_auc = roc_auc_score(y_val, probabilities)

    print("PR-AUC:", round(pr_auc, 6))
    print("ROC-AUC:", round(roc_auc, 6))

    # -----------------------------------------------------
    # THRESHOLD ANALYSIS
    # -----------------------------------------------------

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        threshold_results.append({
            "model": name,
            "threshold": threshold,
            "alerts": int(predictions.sum()),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            )
        })

    # -----------------------------------------------------
    # ALERT BUDGET / TOP-K ANALYSIS
    # -----------------------------------------------------

    order = np.argsort(-probabilities)
    total_fraud = int(y_val.sum())

    for k in alert_budgets:

        actual_k = min(k, len(y_val))
        top_indices = order[:actual_k]

        detected_fraud = int(y_val[top_indices].sum())

        precision_at_k = detected_fraud / actual_k
        recall_at_k = detected_fraud / total_fraud

        budget_results.append({
            "model": name,
            "alert_budget": actual_k,
            "fraud_detected": detected_fraud,
            "non_fraud_alerts": actual_k - detected_fraud,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k
        })

    # -----------------------------------------------------
    # OVERALL RANKING METRICS
    # -----------------------------------------------------

    ranking_results.append({
        "model": name,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "validation_fraud_prevalence": y_val.mean(),
        "validation_transactions": len(y_val),
        "validation_fraud_cases": total_fraud
    })

# ---------------------------------------------------------
# SAVE REPORTS
# ---------------------------------------------------------

threshold_df = pd.DataFrame(threshold_results)
budget_df = pd.DataFrame(budget_results)
ranking_df = pd.DataFrame(ranking_results)

threshold_df.to_csv(
    OUTPUT / "07_threshold_analysis.csv",
    index=False
)

budget_df.to_csv(
    OUTPUT / "07_alert_budget_analysis.csv",
    index=False
)

ranking_df.to_csv(
    OUTPUT / "07_ranking_metrics.csv",
    index=False
)

# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 85)
print("THRESHOLD ANALYSIS")
print("=" * 85)

for name in models:
    print(f"\n{name}")
    print(
        threshold_df[threshold_df["model"] == name]
        .round(5)
        .to_string(index=False)
    )

print("\n" + "=" * 85)
print("ALERT BUDGET ANALYSIS")
print("=" * 85)

print(budget_df.round(5).to_string(index=False))

print("\n" + "=" * 85)
print("RANKING METRICS")
print("=" * 85)

print(ranking_df.round(6).to_string(index=False))

print("\nGENERATED FILES")
print(OUTPUT / "07_threshold_analysis.csv")
print(OUTPUT / "07_alert_budget_analysis.csv")
print(OUTPUT / "07_ranking_metrics.csv")

print("\nEVALUATION COMPLETE")
