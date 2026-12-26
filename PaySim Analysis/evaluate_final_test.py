import json
import time
import joblib
import pandas as pd
import numpy as np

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

MODEL_PATH = MODELS / "paysim_random_forest.joblib"
TEST_PATH = BASE / "paysim_test.csv.gz"

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

TARGET = "isFraud"
THRESHOLD = 0.60

print("=" * 85)
print("FINAL HELD-OUT PAYSIM TEST EVALUATION")
print("=" * 85)

# ---------------------------------------------------------
# LOAD TEST DATA
# ---------------------------------------------------------

print("\nLoading held-out test partition...")

df = pd.read_csv(
    TEST_PATH,
    compression="gzip",
    dtype={"type": "category", TARGET: "int8"}
)

X_test = df[FEATURES]
y_test = df[TARGET].to_numpy()

print("\nTest transactions:", len(y_test))
print("Test fraud cases:", int(y_test.sum()))
print("Test fraud prevalence:", round(y_test.mean() * 100, 6), "%")

# ---------------------------------------------------------
# LOAD FROZEN MODEL
# ---------------------------------------------------------

print("\nLoading previously trained Random Forest...")

model = joblib.load(MODEL_PATH)

# ---------------------------------------------------------
# GENERATE PREDICTIONS
# ---------------------------------------------------------

print("\nGenerating predictions...")

start = time.time()

probabilities = model.predict_proba(X_test)[:, 1]

prediction_seconds = round(time.time() - start, 2)

predictions = (probabilities >= THRESHOLD).astype(int)

print("Prediction time:", prediction_seconds, "seconds")
print("Frozen threshold:", THRESHOLD)

# ---------------------------------------------------------
# CALCULATE METRICS
# ---------------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()

results = {
    "model": "Random Forest",
    "evaluation": "Final held-out chronological test",
    "threshold": THRESHOLD,
    "test_transactions": int(len(y_test)),
    "test_fraud_cases": int(y_test.sum()),
    "test_fraud_prevalence_pct": float(y_test.mean() * 100),
    "pr_auc": float(average_precision_score(y_test, probabilities)),
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "precision": float(precision_score(
        y_test, predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, predictions, zero_division=0
    )),
    "f1": float(f1_score(
        y_test, predictions, zero_division=0
    )),
    "true_positives": int(tp),
    "false_positives": int(fp),
    "true_negatives": int(tn),
    "false_negatives": int(fn),
    "prediction_seconds": prediction_seconds
}

# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

OUTPUT_FILE = OUTPUT / "08_final_test_metrics.json"

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=4)

pd.DataFrame([results]).to_csv(
    OUTPUT / "08_final_test_metrics.csv",
    index=False
)

# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 85)
print("FINAL TEST RESULTS")
print("=" * 85)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nConfusion matrix:")
print("True negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

print("\nSaved:")
print(OUTPUT_FILE)
print(OUTPUT / "08_final_test_metrics.csv")

print("\nFINAL TEST EVALUATION COMPLETE")
