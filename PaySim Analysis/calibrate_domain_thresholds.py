import pandas as pd
from itertools import product

INPUT = "data/paysim/processed/paysim_validation_transfer_predictions.csv.gz"
OUTPUT = "PaySim Analysis/reports/10_threshold_calibration.csv"
SUMMARY = "PaySim Analysis/reports/10_threshold_calibration_summary.md"

df = pd.read_csv(INPUT)

required = {
    "type",
    "isFraud",
    "Amount_to_Type_Median_Ratio",
    "Statistical_Anomaly_Flag",
    "Adapted_Contextual_Flag",
    "Combined_Anomaly_Flag",
}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

df["isFraud"] = df["isFraud"].astype(int)
df["Amount_to_Type_Median_Ratio"] = pd.to_numeric(
    df["Amount_to_Type_Median_Ratio"], errors="coerce"
)

cashout_thresholds = [1.25, 2, 3, 5, 8]
transfer_thresholds = [1.25, 2, 3, 5, 8]

y = df["isFraud"].to_numpy()
total_fraud = int(y.sum())
results = []

for cashout_threshold, transfer_threshold in product(
    cashout_thresholds, transfer_thresholds
):
    prediction = (
        (
            (df["type"] == "CASH_OUT")
            & (df["Amount_to_Type_Median_Ratio"] >= cashout_threshold)
        )
        |
        (
            (df["type"] == "TRANSFER")
            & (df["Amount_to_Type_Median_Ratio"] >= transfer_threshold)
        )
    ).astype(int).to_numpy()

    tp = int(((prediction == 1) & (y == 1)).sum())
    fp = int(((prediction == 1) & (y == 0)).sum())
    fn = int(((prediction == 0) & (y == 1)).sum())
    tn = int(((prediction == 0) & (y == 0)).sum())

    alerts = tp + fp
    precision = tp / alerts if alerts else 0
    recall = tp / total_fraud if total_fraud else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0

    results.append({
        "cash_out_threshold": cashout_threshold,
        "transfer_threshold": transfer_threshold,
        "alerts": alerts,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "alert_rate_pct": alerts / len(df) * 100,
    })

results_df = pd.DataFrame(results).sort_values(
    ["f1", "precision", "recall"],
    ascending=False
)

results_df.to_csv(OUTPUT, index=False)

# Existing detector results for comparison.
baseline_rows = []

for column in [
    "Statistical_Anomaly_Flag",
    "Adapted_Contextual_Flag",
    "Combined_Anomaly_Flag",
]:
    prediction = df[column].astype(int).to_numpy()

    tp = int(((prediction == 1) & (y == 1)).sum())
    fp = int(((prediction == 1) & (y == 0)).sum())
    fn = int(((prediction == 0) & (y == 1)).sum())
    tn = int(((prediction == 0) & (y == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / total_fraud if total_fraud else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    baseline_rows.append({
        "detector": column,
        "alerts": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

best = results_df.iloc[0]

with open(SUMMARY, "w") as file:
    file.write("# PaySim Domain-Specific Threshold Calibration\n\n")
    file.write("Validation-only comparison of type-specific amount-ratio thresholds.\n\n")
    file.write(f"- Validation transactions: {len(df):,}\n")
    file.write(f"- Validation fraud cases: {total_fraud:,}\n")
    file.write("- Type medians and amount ratios were prepared using training data.\n")
    file.write("- Validation labels were used to compare candidate thresholds.\n")
    file.write("- Held-out test data was not used for calibration.\n\n")

    file.write("## Best candidate by validation F1\n\n")
    file.write(best.to_string())
    file.write("\n\n## Existing detector comparison\n\n")
    file.write(pd.DataFrame(baseline_rows).to_string(index=False))
    file.write("\n\n## Top 10 threshold combinations\n\n")
    file.write(results_df.head(10).to_string(index=False))
    file.write("\n")

print("\nDOMAIN-SPECIFIC THRESHOLD CALIBRATION")
print("=" * 75)
print("\nTOP 10 THRESHOLD COMBINATIONS")
print(results_df.head(10).to_string(index=False))

print("\nEXISTING DETECTOR COMPARISON")
print(pd.DataFrame(baseline_rows).to_string(index=False))

print("\nBEST VALIDATION CALIBRATION")
print(best.to_string())

print("\nSaved:")
print(OUTPUT)
print(SUMMARY)
