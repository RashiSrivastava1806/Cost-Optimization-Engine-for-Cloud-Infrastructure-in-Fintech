from pathlib import Path
import pandas as pd

DATA_PATH = Path(
    "data/paysim/processed/"
    "paysim_validation_transfer_predictions.csv.gz"
)

REPORT_DIR = Path("PaySim Analysis/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

print("=" * 75)
print("CROSS-DOMAIN FALSE POSITIVE DIAGNOSTICS")
print("=" * 75)

df = pd.read_csv(DATA_PATH)

detectors = [
    "Statistical_Anomaly_Flag",
    "Adapted_Contextual_Flag",
    "Combined_Anomaly_Flag",
]

# --------------------------------------------------
# 1. OVERALL DETECTOR DIAGNOSTICS
# --------------------------------------------------

overall_results = []

for detector in detectors:

    flagged = df[detector] == 1

    tp = int((flagged & (df["isFraud"] == 1)).sum())
    fp = int((flagged & (df["isFraud"] == 0)).sum())

    overall_results.append({
        "detector": detector,
        "total_alerts": int(flagged.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "fraud_precision_pct": (
            tp / (tp + fp) * 100 if tp + fp else 0
        ),
    })

overall = pd.DataFrame(overall_results)

overall.to_csv(
    REPORT_DIR / "10_overall_diagnostics.csv",
    index=False,
)

# --------------------------------------------------
# 2. FALSE POSITIVES BY TRANSACTION TYPE
# --------------------------------------------------

type_results = []

for transaction_type, group in df.groupby("type"):

    for detector in detectors:

        flagged = group[detector] == 1
        legitimate = group["isFraud"] == 0

        false_positives = int(
            (flagged & legitimate).sum()
        )

        true_positives = int(
            (flagged & (group["isFraud"] == 1)).sum()
        )

        type_results.append({
            "transaction_type": transaction_type,
            "detector": detector,
            "transactions": len(group),
            "fraud_cases": int(group["isFraud"].sum()),
            "alerts": int(flagged.sum()),
            "false_positives": false_positives,
            "true_positives": true_positives,
            "false_positive_rate_pct": (
                false_positives / int(legitimate.sum()) * 100
                if legitimate.sum() else 0
            ),
        })

by_type = pd.DataFrame(type_results)

by_type.to_csv(
    REPORT_DIR / "10_false_positives_by_type.csv",
    index=False,
)

# --------------------------------------------------
# 3. STATISTICAL OUTLIER COUNT ANALYSIS
# --------------------------------------------------

outlier_results = []

for fraud_status, group in df.groupby("isFraud"):

    label = "Fraud" if fraud_status == 1 else "Legitimate"

    for count_column in [
        "IQR_Outlier_Count",
        "ZScore_Outlier_Count",
    ]:

        distribution = group[count_column].value_counts(
            normalize=True
        ).sort_index()

        for count, proportion in distribution.items():

            outlier_results.append({
                "transaction_group": label,
                "outlier_method": count_column,
                "outlier_count": int(count),
                "transaction_count": int(
                    (group[count_column] == count).sum()
                ),
                "percentage": float(proportion * 100),
            })

outlier_distribution = pd.DataFrame(outlier_results)

outlier_distribution.to_csv(
    REPORT_DIR / "10_outlier_count_distribution.csv",
    index=False,
)

# --------------------------------------------------
# 4. FALSE POSITIVE AMOUNT AND CONTEXTUAL RATIO
# --------------------------------------------------

false_positive_rows = []

for detector in detectors:

    false_positives = df[
        (df[detector] == 1)
        & (df["isFraud"] == 0)
    ]

    false_positive_rows.append({
        "detector": detector,
        "false_positive_count": len(false_positives),
        "mean_amount": false_positives["amount"].mean(),
        "median_amount": false_positives["amount"].median(),
        "mean_type_ratio": (
            false_positives[
                "Amount_to_Type_Median_Ratio"
            ].mean()
        ),
        "median_type_ratio": (
            false_positives[
                "Amount_to_Type_Median_Ratio"
            ].median()
        ),
        "mean_iqr_outlier_count": (
            false_positives["IQR_Outlier_Count"].mean()
        ),
        "mean_zscore_outlier_count": (
            false_positives["ZScore_Outlier_Count"].mean()
        ),
    })

false_positive_profile = pd.DataFrame(false_positive_rows)

false_positive_profile.to_csv(
    REPORT_DIR / "10_false_positive_profile.csv",
    index=False,
)

# --------------------------------------------------
# 5. WRITE SUMMARY REPORT
# --------------------------------------------------

report = [
    "# Commit 10: False Positive Diagnostic Analysis",
    "",
    "## Objective",
    "",
    "Investigate the false-positive behaviour of the "
    "FinOptiCloud-derived screening rules on PaySim validation data.",
    "",
    "Only the validation partition is used in this diagnostic.",
    "The held-out test partition is not used for calibration.",
    "",
    "## Overall detector results",
    "",
    overall.to_string(index=False),
    "",
    "## False positives by transaction type",
    "",
    by_type.to_string(index=False),
    "",
    "## False-positive profiles",
    "",
    false_positive_profile.to_string(index=False),
    "",
    "## Outlier-count distributions",
    "",
    outlier_distribution.to_string(index=False),
    "",
    "## Interpretation limitations",
    "",
    "- Outlier counts show how many features crossed each threshold, "
    "but do not identify which features caused each false positive.",
    "- The current saved predictions do not preserve individual "
    "feature-level outlier flags.",
    "- Transaction type is not equivalent to cloud service category.",
    "- False-positive patterns are diagnostic evidence, not proof "
    "of the cause of a model error.",
    "- No thresholds are changed in this diagnostic.",
]

report_path = REPORT_DIR / "10_false_positive_diagnostic_report.md"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8",
)

print("\nOVERALL RESULTS")
print(overall.to_string(index=False))

print("\nFALSE POSITIVES BY TRANSACTION TYPE")
print(by_type.to_string(index=False))

print("\nFALSE POSITIVE PROFILES")
print(false_positive_profile.to_string(index=False))

print("\nGenerated reports:")
for filename in [
    "10_overall_diagnostics.csv",
    "10_false_positives_by_type.csv",
    "10_outlier_count_distribution.csv",
    "10_false_positive_profile.csv",
    "10_false_positive_diagnostic_report.md",
]:
    print(REPORT_DIR / filename)

print("\nDIAGNOSTIC ANALYSIS COMPLETE")
