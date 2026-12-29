import numpy as np
import pandas as pd

INPUT = "data/paysim/processed/paysim_test_transfer_predictions.csv.gz"

METRICS_OUTPUT = "PaySim Analysis/reports/10_origin_balance_test_metrics.csv"
TYPE_OUTPUT = "PaySim Analysis/reports/10_origin_balance_test_by_type.csv"
REPORT_OUTPUT = "PaySim Analysis/reports/10_origin_balance_test_report.md"

df = pd.read_csv(INPUT)

required = {"type", "amount", "oldbalanceOrg", "isFraud"}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

df["isFraud"] = df["isFraud"].astype(int)

# Frozen rule selected using validation data only.
df["Origin_Balance_Equality_Flag"] = (
    np.isclose(
        df["amount"],
        df["oldbalanceOrg"],
        rtol=0,
        atol=0.01
    )
    & (df["oldbalanceOrg"] > 0)
).astype(int)

y = df["isFraud"].to_numpy()
pred = df["Origin_Balance_Equality_Flag"].to_numpy()

tp = int(((pred == 1) & (y == 1)).sum())
fp = int(((pred == 1) & (y == 0)).sum())
fn = int(((pred == 0) & (y == 1)).sum())
tn = int(((pred == 0) & (y == 0)).sum())

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)
fpr = fp / (fp + tn) if fp + tn else 0

metrics = pd.DataFrame([{
    "transactions": len(df),
    "fraud_cases": int(y.sum()),
    "fraud_prevalence_pct": y.mean() * 100,
    "alerts": tp + fp,
    "true_positives": tp,
    "false_positives": fp,
    "true_negatives": tn,
    "false_negatives": fn,
    "precision_pct": precision * 100,
    "recall_pct": recall * 100,
    "f1": f1,
    "false_positive_rate_pct": fpr * 100,
    "alert_rate_pct": pred.mean() * 100,
}])

metrics.to_csv(METRICS_OUTPUT, index=False)

df["true_positive"] = (
    (df["Origin_Balance_Equality_Flag"] == 1)
    & (df["isFraud"] == 1)
).astype(int)

df["false_positive"] = (
    (df["Origin_Balance_Equality_Flag"] == 1)
    & (df["isFraud"] == 0)
).astype(int)

by_type = (
    df.groupby("type")
    .agg(
        transactions=("isFraud", "size"),
        fraud_cases=("isFraud", "sum"),
        alerts=("Origin_Balance_Equality_Flag", "sum"),
        true_positives=("true_positive", "sum"),
        false_positives=("false_positive", "sum"),
    )
    .reset_index()
)

by_type.to_csv(TYPE_OUTPUT, index=False)

with open(REPORT_OUTPUT, "w") as file:
    file.write("# Origin-Balance Equality Rule — Held-Out Test Evaluation\n\n")
    file.write("## Frozen rule\n\n")
    file.write(
        "Alert when amount is within ₹0.01 of oldbalanceOrg "
        "and oldbalanceOrg is greater than zero.\n\n"
    )
    file.write(
        "The rule was selected using validation results and was not "
        "recalibrated using test labels.\n\n"
    )
    file.write("## Overall test metrics\n\n")
    file.write(metrics.to_string(index=False))
    file.write("\n\n## Results by transaction type\n\n")
    file.write(by_type.to_string(index=False))
    file.write("\n")

print("\nFROZEN ORIGIN-BALANCE RULE — HELD-OUT TEST")
print("=" * 75)
print(metrics.to_string(index=False))

print("\nRESULTS BY TRANSACTION TYPE")
print(by_type.to_string(index=False))

print("\nSaved:")
print(METRICS_OUTPUT)
print(TYPE_OUTPUT)
print(REPORT_OUTPUT)
