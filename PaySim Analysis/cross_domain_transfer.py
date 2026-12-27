from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

DATA_DIR = PROJECT_ROOT / "data" / "paysim" / "processed"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "paysim_train.csv.gz"
VALIDATION_PATH = DATA_DIR / "paysim_validation.csv.gz"
TEST_PATH = DATA_DIR / "paysim_test.csv.gz"

NUMERIC_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
]

TARGET = "isFraud"
GROUP_FEATURE = "type"

IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 3.0
CONTEXTUAL_RATIO_THRESHOLD = 1.25

READ_COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud",
]

DTYPES = {
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "oldbalanceDest": "float32",
    "isFraud": "int8",
}


# --------------------------------------------------
# 1. LOAD CHRONOLOGICAL PARTITIONS
# --------------------------------------------------

def load_partition(path, partition_name):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing partition: {path}\n"
            "Run the PaySim partition creation workflow first."
        )

    print(f"\nLoading {partition_name} partition...")

    df = pd.read_csv(
        path,
        usecols=READ_COLUMNS,
        dtype=DTYPES,
        compression="gzip",
    )

    if df.empty:
        raise ValueError(f"{partition_name} partition is empty.")

    if df[READ_COLUMNS].isna().any().any():
        raise ValueError(
            f"Missing values found in {partition_name} partition."
        )

    print(f"Transactions: {len(df):,}")
    print(f"Fraud cases: {int(df[TARGET].sum()):,}")
    print(f"Fraud prevalence: {df[TARGET].mean() * 100:.6f}%")

    return df


# --------------------------------------------------
# 2. FIT STATISTICAL THRESHOLDS ON TRAINING DATA
# --------------------------------------------------

def fit_statistical_thresholds(train_df):

    thresholds = {}

    for feature in NUMERIC_FEATURES:

        values = pd.to_numeric(
            train_df[feature],
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if values.empty:
            raise ValueError(
                f"No valid training values for {feature}."
            )

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))

        iqr = q3 - q1

        mean = float(values.mean())
        std = float(values.std(ddof=0))

        thresholds[feature] = {
            "lower_iqr": q1 - IQR_MULTIPLIER * iqr,
            "upper_iqr": q3 + IQR_MULTIPLIER * iqr,
            "mean": mean,
            "std": std,
        }

    return thresholds


# --------------------------------------------------
# 3. FIT CONTEXTUAL BENCHMARKS ON TRAINING DATA
# --------------------------------------------------

def fit_contextual_benchmarks(train_df):

    type_medians = (
        train_df.groupby(
            GROUP_FEATURE,
            observed=True,
        )["amount"]
        .median()
        .to_dict()
    )

    overall_median = float(
        train_df["amount"].median()
    )

    return type_medians, overall_median


# --------------------------------------------------
# 4. APPLY STATISTICAL AND CONTEXTUAL DETECTION
# --------------------------------------------------

def apply_detector(
    df,
    statistical_thresholds,
    contextual_benchmarks,
):

    result = df.copy()

    result["IQR_Outlier_Count"] = 0
    result["ZScore_Outlier_Count"] = 0

    statistical_flags = []

    for feature, limits in statistical_thresholds.items():

        values = result[feature]

        iqr_flag = (
            (values < limits["lower_iqr"])
            | (values > limits["upper_iqr"])
        ).fillna(False)

        if limits["std"] > 0:

            z_scores = (
                values - limits["mean"]
            ) / limits["std"]

            z_flag = (
                z_scores.abs() > ZSCORE_THRESHOLD
            ).fillna(False)

        else:

            z_flag = pd.Series(
                False,
                index=result.index,
            )

        safe_name = feature.replace(" ", "_")

        result[f"{safe_name}_IQR_Outlier"] = (
            iqr_flag.astype("int8")
        )

        result[f"{safe_name}_ZScore_Outlier"] = (
            z_flag.astype("int8")
        )

        result["IQR_Outlier_Count"] += (
            iqr_flag.astype("int8")
        )

        result["ZScore_Outlier_Count"] += (
            z_flag.astype("int8")
        )

        statistical_flags.append(
            iqr_flag | z_flag
        )

    # Statistical anomaly:
    # At least one feature crosses either threshold.

    result["Statistical_Anomaly_Flag"] = (
        pd.concat(
            statistical_flags,
            axis=1,
        )
        .any(axis=1)
        .astype("int8")
    )

    # Adapted contextual detection:
    # Compare transaction amount with the training
    # median amount for the corresponding transaction type.

    type_medians, overall_median = contextual_benchmarks

    result["Type_Median_Amount"] = (
        result[GROUP_FEATURE]
        .map(type_medians)
        .astype("float64")
        .fillna(overall_median)
    )

    result["Is_Unseen_Transaction_Type"] = (
        ~result[GROUP_FEATURE].isin(type_medians.keys())
    ).astype("int8")

    denominator = result["Type_Median_Amount"].replace(
        0,
        np.nan,
    )

    result["Amount_to_Type_Median_Ratio"] = (
        result["amount"] / denominator
    )

    result["Adapted_Contextual_Flag"] = (
        result["Amount_to_Type_Median_Ratio"]
        >= CONTEXTUAL_RATIO_THRESHOLD
    ).fillna(False).astype("int8")

    # Combined anomaly screening.

    result["Combined_Anomaly_Flag"] = (
        (
            result["Statistical_Anomaly_Flag"] == 1
        )
        |
        (
            result["Adapted_Contextual_Flag"] == 1
        )
    ).astype("int8")

    return result


# --------------------------------------------------
# 5. EVALUATE DETECTOR FLAGS AGAINST FRAUD LABELS
# --------------------------------------------------

def evaluate_flags(df, flag_column, partition_name):

    y_true = df[TARGET].astype("int8").to_numpy()
    y_pred = df[flag_column].astype("int8").to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    total = len(df)
    fraud_count = int(y_true.sum())
    alert_count = int(y_pred.sum())

    return {
        "partition": partition_name,
        "detector": flag_column,
        "transactions": total,
        "fraud_cases": fraud_count,
        "fraud_prevalence_pct": (
            fraud_count / total * 100
        ),
        "alerts": alert_count,
        "anomaly_rate_pct": (
            alert_count / total * 100
        ),
        "alerts_per_1000_transactions": (
            alert_count / total * 1000
        ),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": (
            float(fp / (fp + tn))
            if (fp + tn) > 0 else 0.0
        ),
    }


def evaluate_partition(df, partition_name):

    flag_columns = [
        "Statistical_Anomaly_Flag",
        "Adapted_Contextual_Flag",
        "Combined_Anomaly_Flag",
    ]

    return [
        evaluate_flags(df, flag, partition_name)
        for flag in flag_columns
    ]


# --------------------------------------------------
# 6. SAVE ROW-LEVEL PREDICTIONS LOCALLY
# --------------------------------------------------

def save_predictions(df, partition_name):

    output_path = (
        DATA_DIR
        / f"paysim_{partition_name}_transfer_predictions.csv.gz"
    )

    output_columns = [
        "type",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "isFraud",
        "IQR_Outlier_Count",
        "ZScore_Outlier_Count",
        "Statistical_Anomaly_Flag",
        "Type_Median_Amount",
        "Amount_to_Type_Median_Ratio",
        "Is_Unseen_Transaction_Type",
        "Adapted_Contextual_Flag",
        "Combined_Anomaly_Flag",
    ]

    df[output_columns].to_csv(
        output_path,
        index=False,
        compression="gzip",
    )

    print(f"Saved predictions: {output_path}")


# --------------------------------------------------
# 7. SAVE THRESHOLD CONFIGURATION
# --------------------------------------------------

def save_configuration(
    statistical_thresholds,
    contextual_benchmarks,
):

    type_medians, overall_median = contextual_benchmarks

    lines = [
        "# PaySim Cross-Domain Detector Configuration",
        "",
        "Thresholds and contextual benchmarks were fitted using training data only.",
        "",
        "## Statistical thresholds",
        "",
        "| Feature | Lower IQR | Upper IQR | Mean | Standard deviation |",
        "|---|---:|---:|---:|---:|",
    ]

    for feature, values in statistical_thresholds.items():

        lines.append(
            f"| {feature} "
            f"| {values['lower_iqr']:.6f} "
            f"| {values['upper_iqr']:.6f} "
            f"| {values['mean']:.6f} "
            f"| {values['std']:.6f} |"
        )

    lines.extend([
        "",
        "## Contextual benchmarks",
        "",
        f"Overall training median amount: {overall_median:.6f}",
        "",
        "| Transaction type | Training median amount |",
        "|---|---:|",
    ])

    for transaction_type, median in sorted(type_medians.items()):

        lines.append(
            f"| {transaction_type} | {median:.6f} |"
        )

    lines.extend([
        "",
        "## Fixed configuration",
        "",
        f"- IQR multiplier: {IQR_MULTIPLIER}",
        f"- Z-score threshold: {ZSCORE_THRESHOLD}",
        f"- Contextual ratio threshold: {CONTEXTUAL_RATIO_THRESHOLD}",
        "- Statistical rule: any compatible feature crosses IQR or Z-score threshold.",
        "- Adapted contextual rule: amount is at least 1.25 times its transaction-type training median.",
        "- Combined rule: statistical OR adapted contextual flag.",
        "",
        "The contextual rule is an adaptation, not a reproduction of the original cloud rule. PaySim does not contain CPU or memory utilization.",
    ])

    path = REPORT_DIR / "09_transfer_configuration.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# --------------------------------------------------
# 8. SAVE METRIC REPORTS
# --------------------------------------------------

def save_metrics_report(metrics_df, partition_name):

    subset = metrics_df[
        metrics_df["partition"] == partition_name
    ]

    lines = [
        f"# PaySim Cross-Domain Transfer — {partition_name.title()} Results",
        "",
        "The detector flags are compared with PaySim's isFraud label. This measures overlap with simulated fraud, not every possible type of anomaly.",
        "",
        "| Detector | Alerts | Anomaly rate | Precision | Recall | F1 | False positives | False negatives |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in subset.iterrows():

        lines.append(
            f"| {row['detector']} "
            f"| {int(row['alerts']):,} "
            f"| {row['anomaly_rate_pct']:.4f}% "
            f"| {row['precision']:.6f} "
            f"| {row['recall']:.6f} "
            f"| {row['f1']:.6f} "
            f"| {int(row['false_positives']):,} "
            f"| {int(row['false_negatives']):,} |"
        )

    lines.extend([
        "",
        "## Interpretation cautions",
        "",
        "- The original cloud contextual detector requires CPU and memory utilization; these are absent from PaySim.",
        "- The adapted contextual detector uses transaction-type median amount.",
        "- A high transaction amount does not automatically imply fraud.",
        "- Statistical outliers are not necessarily fraudulent.",
        "- PaySim is synthetic, limiting real-world conclusions.",
        "- Precision depends on fraud prevalence.",
    ])

    path = REPORT_DIR / (
        f"09_transfer_{partition_name}_summary.md"
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def save_final_assessment(metrics_df):

    validation = metrics_df[
        metrics_df["partition"] == "validation"
    ]

    test = metrics_df[
        metrics_df["partition"] == "test"
    ]

    lines = [
        "# Cross-Domain Transferability Assessment",
        "",
        "## 1. Objective",
        "",
        "This experiment evaluates whether selected statistical and contextual principles from FinOptiCloud's cloud anomaly detection methodology can be applied to the PaySim synthetic financial transaction dataset.",
        "",
        "## 2. Methodological distinction",
        "",
        "FinOptiCloud uses statistical IQR and Z-score screening together with contextual logic involving low CPU/memory utilization and high cost relative to a service benchmark.",
        "",
        "PaySim does not contain CPU or memory utilization. Therefore, the original contextual rule cannot be reproduced unchanged.",
        "",
        "## 3. Experiments",
        "",
        "- Statistical: IQR and Z-score screening on amount, oldbalanceOrg and oldbalanceDest.",
        "- Adapted contextual: amount compared with the training median for its transaction type.",
        "- Combined: statistical OR adapted contextual flag.",
        "",
        "## 4. Validation results",
        "",
        "| Detector | Precision | Recall | F1 | Alerts |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, row in validation.iterrows():

        lines.append(
            f"| {row['detector']} "
            f"| {row['precision']:.6f} "
            f"| {row['recall']:.6f} "
            f"| {row['f1']:.6f} "
            f"| {int(row['alerts']):,} |"
        )

    lines.extend([
        "",
        "## 5. Held-out test results",
        "",
        "| Detector | Precision | Recall | F1 | Alerts |",
        "|---|---:|---:|---:|---:|",
    ])

    for _, row in test.iterrows():

        lines.append(
            f"| {row['detector']} "
            f"| {row['precision']:.6f} "
            f"| {row['recall']:.6f} "
            f"| {row['f1']:.6f} "
            f"| {int(row['alerts']):,} |"
        )

    lines.extend([
        "",
        "## 6. Transferability interpretation",
        "",
        "The IQR and Z-score procedures are mathematically portable to compatible numerical features. Their usefulness for fraud identification must be judged from the observed results.",
        "",
        "The original contextual rule is not directly transferable because PaySim lacks the resource-utilization measurements on which that rule depends.",
        "",
        "The transaction-type median rule is an adaptation, not an unchanged transfer of the original contextual detector.",
        "",
        "## 7. Limitations",
        "",
        "- PaySim is synthetic rather than a real banking dataset.",
        "- Fraud labels identify simulated fraud, not every possible anomaly.",
        "- Monetary values and transaction types have different meanings from cloud costs and services.",
        "- The detector does not use fraud labels to fit thresholds, but evaluation uses the available labels.",
        "- The contextual ratio threshold is a heuristic, not a fraud-optimized threshold.",
        "- Results do not establish direct transfer of the complete FinOptiCloud system.",
        "",
        "## 8. Conclusion",
        "",
        "This experiment distinguishes transferable statistical procedures from domain-specific contextual assumptions. Successful application of IQR or Z-score screening would support feature-level methodological portability, not universal anomaly detection or direct transfer of the complete FinOptiCloud detector.",
        "",
        "The PaySim Random Forest is a separate supervised baseline and is not treated as a transferred FinOptiCloud model.",
    ])

    path = REPORT_DIR / (
        "09_cross_domain_transferability_assessment.md"
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# --------------------------------------------------
# 9. MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 80)
    print("FINOPTICLOUD TO PAYSIM CROSS-DOMAIN TRANSFER EXPERIMENT")
    print("=" * 80)

    train_df = load_partition(
        TRAIN_PATH,
        "training",
    )

    validation_df = load_partition(
        VALIDATION_PATH,
        "validation",
    )

    print("\nFitting statistical thresholds on training data...")

    statistical_thresholds = fit_statistical_thresholds(
        train_df
    )

    print("Fitting contextual benchmarks on training data...")

    contextual_benchmarks = fit_contextual_benchmarks(
        train_df
    )

    save_configuration(
        statistical_thresholds,
        contextual_benchmarks,
    )

    del train_df

    # Validation evaluation

    print("\nApplying detector to validation data...")

    validation_result = apply_detector(
        validation_df,
        statistical_thresholds,
        contextual_benchmarks,
    )

    validation_metrics = evaluate_partition(
        validation_result,
        "validation",
    )

    save_predictions(
        validation_result,
        "validation",
    )

    del validation_df
    del validation_result

    # Frozen held-out test evaluation

    test_df = load_partition(
        TEST_PATH,
        "test",
    )

    print("\nApplying frozen detector to held-out test data...")

    test_result = apply_detector(
        test_df,
        statistical_thresholds,
        contextual_benchmarks,
    )

    test_metrics = evaluate_partition(
        test_result,
        "test",
    )

    save_predictions(
        test_result,
        "test",
    )

    all_metrics = validation_metrics + test_metrics

    metrics_df = pd.DataFrame(all_metrics)

    validation_csv = (
        REPORT_DIR / "09_transfer_validation_metrics.csv"
    )

    test_csv = (
        REPORT_DIR / "09_transfer_test_metrics.csv"
    )

    combined_csv = (
        REPORT_DIR / "09_transfer_all_metrics.csv"
    )

    metrics_df[
        metrics_df["partition"] == "validation"
    ].to_csv(
        validation_csv,
        index=False,
    )

    metrics_df[
        metrics_df["partition"] == "test"
    ].to_csv(
        test_csv,
        index=False,
    )

    metrics_df.to_csv(
        combined_csv,
        index=False,
    )

    save_metrics_report(
        metrics_df,
        "validation",
    )

    save_metrics_report(
        metrics_df,
        "test",
    )

    save_final_assessment(metrics_df)

    print("\n" + "=" * 80)
    print("CROSS-DOMAIN TRANSFER RESULTS")
    print("=" * 80)

    display_columns = [
        "partition",
        "detector",
        "alerts",
        "precision",
        "recall",
        "f1",
        "false_positives",
        "false_negatives",
    ]

    print(
        metrics_df[display_columns].to_string(
            index=False,
            formatters={
                "precision": "{:.6f}".format,
                "recall": "{:.6f}".format,
                "f1": "{:.6f}".format,
            },
        )
    )

    print("\nGenerated reports:")
    print(validation_csv)
    print(test_csv)
    print(combined_csv)

    print("\nCROSS-DOMAIN TRANSFER EXPERIMENT COMPLETE")


if __name__ == "__main__":
    main()
