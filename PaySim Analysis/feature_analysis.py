import pandas as pd
from pathlib import Path

DATA_PATH = "data/paysim/paysim.csv"
OUTPUT_DIR = Path("PaySim Analysis/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

numeric_features = [
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "newbalanceOrig",
    "newbalanceDest"
]

numeric_stats = {}
type_stats = {}
balance_stats = {}

for chunk in pd.read_csv(DATA_PATH, chunksize=250_000):

    # Numerical feature statistics by fraud label
    for label, group in chunk.groupby("isFraud"):
        label = int(label)

        if label not in numeric_stats:
            numeric_stats[label] = {
                feature: {
                    "count": 0,
                    "sum": 0.0,
                    "min": float("inf"),
                    "max": float("-inf")
                }
                for feature in numeric_features
            }

        for feature in numeric_features:
            values = group[feature]

            stats = numeric_stats[label][feature]
            stats["count"] += len(values)
            stats["sum"] += values.sum()
            stats["min"] = min(stats["min"], values.min())
            stats["max"] = max(stats["max"], values.max())

    # Transaction type and fraud distribution
    grouped_types = chunk.groupby("type").agg(
        transactions=("isFraud", "size"),
        fraud_cases=("isFraud", "sum")
    )

    for transaction_type, row in grouped_types.iterrows():
        if transaction_type not in type_stats:
            type_stats[transaction_type] = {
                "transactions": 0,
                "fraud_cases": 0
            }

        type_stats[transaction_type]["transactions"] += int(row["transactions"])
        type_stats[transaction_type]["fraud_cases"] += int(row["fraud_cases"])

    # Balance consistency indicators
    chunk["origin_mismatch"] = (
        (chunk["newbalanceOrig"] -
         (chunk["oldbalanceOrg"] - chunk["amount"])).abs() > 0.01
    )

    chunk["destination_mismatch"] = (
        (chunk["newbalanceDest"] -
         (chunk["oldbalanceDest"] + chunk["amount"])).abs() > 0.01
    )

    chunk["amount_exceeds_origin"] = (
        chunk["amount"] > chunk["oldbalanceOrg"]
    )

    grouped_balance = chunk.groupby(["type", "isFraud"]).agg(
        transactions=("isFraud", "size"),
        origin_mismatch=("origin_mismatch", "sum"),
        destination_mismatch=("destination_mismatch", "sum"),
        amount_exceeds_origin=("amount_exceeds_origin", "sum")
    )

    for (transaction_type, label), row in grouped_balance.iterrows():
        key = (transaction_type, int(label))

        if key not in balance_stats:
            balance_stats[key] = {
                "transactions": 0,
                "origin_mismatch": 0,
                "destination_mismatch": 0,
                "amount_exceeds_origin": 0
            }

        for column in balance_stats[key]:
            balance_stats[key][column] += int(row[column])

# Numerical statistics output
numeric_rows = []

for label, features in numeric_stats.items():
    for feature, stats in features.items():
        numeric_rows.append({
            "fraud_label": label,
            "feature": feature,
            "count": stats["count"],
            "mean": stats["sum"] / stats["count"],
            "minimum": stats["min"],
            "maximum": stats["max"]
        })

numeric_df = pd.DataFrame(numeric_rows)
numeric_df.to_csv(
    OUTPUT_DIR / "numerical_feature_statistics.csv",
    index=False
)

# Transaction type output
type_rows = []

for transaction_type, stats in type_stats.items():
    count = stats["transactions"]
    fraud = stats["fraud_cases"]

    type_rows.append({
        "transaction_type": transaction_type,
        "transactions": count,
        "fraud_cases": fraud,
        "fraud_rate_pct": fraud / count * 100
    })

type_df = pd.DataFrame(type_rows).sort_values("transaction_type")
type_df.to_csv(
    OUTPUT_DIR / "transaction_type_fraud_analysis.csv",
    index=False
)

# Balance consistency output
balance_rows = []

for (transaction_type, label), stats in balance_stats.items():
    count = stats["transactions"]

    balance_rows.append({
        "transaction_type": transaction_type,
        "fraud_label": label,
        "transactions": count,
        "origin_mismatch_count": stats["origin_mismatch"],
        "origin_mismatch_pct": stats["origin_mismatch"] / count * 100,
        "destination_mismatch_count": stats["destination_mismatch"],
        "destination_mismatch_pct": stats["destination_mismatch"] / count * 100,
        "amount_exceeds_origin_count": stats["amount_exceeds_origin"],
        "amount_exceeds_origin_pct": stats["amount_exceeds_origin"] / count * 100
    })

balance_df = pd.DataFrame(balance_rows).sort_values(
    ["transaction_type", "fraud_label"]
)

balance_df.to_csv(
    OUTPUT_DIR / "balance_consistency_analysis.csv",
    index=False
)

# Generate report
report = [
    "# PaySim Feature Behaviour and Leakage Assessment",
    "",
    "## 1. Numerical feature analysis",
    "",
    "The following statistics compare numerical features between fraud",
    "and non-fraud transactions.",
    "",
    "| Feature | Label | Count | Mean | Minimum | Maximum |",
    "|---|---:|---:|---:|---:|---:|"
]

for _, row in numeric_df.iterrows():
    report.append(
        f"| {row['feature']} | {row['fraud_label']} | "
        f"{row['count']:,} | {row['mean']:,.2f} | "
        f"{row['minimum']:,.2f} | {row['maximum']:,.2f} |"
    )

report += [
    "",
    "## 2. Transaction type and fraud association",
    "",
    "| Type | Transactions | Fraud cases | Fraud rate |",
    "|---|---:|---:|---:|"
]

for _, row in type_df.iterrows():
    report.append(
        f"| {row['transaction_type']} | {row['transactions']:,} | "
        f"{row['fraud_cases']:,} | {row['fraud_rate_pct']:.5f}% |"
    )

report += [
    "",
    "## 3. Balance consistency analysis",
    "",
    "Two accounting-style checks were evaluated:",
    "",
    "**Origin balance:**",
    "",
    "`newbalanceOrig = oldbalanceOrg - amount`",
    "",
    "**Destination balance:**",
    "",
    "`newbalanceDest = oldbalanceDest + amount`",
    "",
    "A discrepancy is recorded when the absolute difference exceeds 0.01.",
    "",
    "The amount-exceeds-origin indicator checks whether the transaction",
    "amount is greater than the sender's old balance.",
    "",
    "| Type | Label | Transactions | Origin mismatch | Destination mismatch | Amount exceeds origin |",
    "|---|---:|---:|---:|---:|---:|"
]

for _, row in balance_df.iterrows():
    report.append(
        f"| {row['transaction_type']} | {row['fraud_label']} | "
        f"{row['transactions']:,} | {row['origin_mismatch_pct']:.3f}% | "
        f"{row['destination_mismatch_pct']:.3f}% | "
        f"{row['amount_exceeds_origin_pct']:.3f}% |"
    )

report += [
    "",
    "## 4. Interpretation",
    "",
    "Balance discrepancies differ substantially across transaction types.",
    "The accounting equations should not be assumed to apply uniformly",
    "to all transaction categories. Merchant-like destinations and",
    "different transaction operations may follow different balance rules.",
    "",
    "The observed differences between fraud and non-fraud groups are",
    "associations in this synthetic dataset. They do not establish that",
    "a discrepancy causes fraud.",
    "",
    "## 5. Feature availability and leakage policy",
    "",
    "| Feature | Availability | Initial model policy |",
    "|---|---|---|",
    "| step | Transaction simulation time | Include cautiously; test without it too |",
    "| type | Transaction type | Include as categorical |",
    "| amount | Transaction amount | Include |",
    "| nameOrig | Origin account identifier | Exclude from baseline |",
    "| oldbalanceOrg | Pre-transaction origin balance | Include cautiously |",
    "| nameDest | Destination account identifier | Exclude from baseline |",
    "| oldbalanceDest | Pre-transaction destination balance | Include cautiously |",
    "| newbalanceOrig | Post-transaction origin balance | Exclude from pre-transaction model |",
    "| newbalanceDest | Post-transaction destination balance | Exclude from pre-transaction model |",
    "| isFraud | Target label | Target only; never an input |",
    "| isFlaggedFraud | Existing detection flag | Exclude from initial model |",
    "",
    "### Pre-transaction feature set",
    "",
    "- step",
    "- type",
    "- amount",
    "- oldbalanceOrg",
    "- oldbalanceDest",
    "",
    "### Retrospective feature set",
    "",
    "The retrospective experiment may additionally use newbalanceOrig,",
    "newbalanceDest and derived balance discrepancy indicators.",
    "Its results must not be presented as real-time pre-transaction",
    "detection performance.",
    "",
    "## 6. Important modelling risks",
    "",
    "1. Transaction type is strongly associated with the fraud label.",
    "2. Post-transaction balances are unavailable before transaction completion.",
    "3. Account identifiers can create memorization and entity leakage risks.",
    "4. Existing fraud flags can leak prior detection decisions.",
    "5. Synthetic balance rules may not represent real banking systems.",
    "",
    "## 7. Conclusion",
    "",
    "The initial modelling experiment will use a restricted pre-transaction",
    "feature set. A separate retrospective experiment can assess the",
    "additional predictive value of post-transaction information.",
    "These experiments will be evaluated separately."
]

(OUTPUT_DIR / "03_feature_and_leakage_assessment.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("=" * 75)
print("FEATURE ANALYSIS COMPLETE")
print("=" * 75)

print("\nTRANSACTION TYPE ANALYSIS")
print(type_df.to_string(index=False))

print("\nBALANCE CONSISTENCY ANALYSIS")
print(balance_df.to_string(index=False))

print("\nGENERATED FILES")
for filename in [
    "numerical_feature_statistics.csv",
    "transaction_type_fraud_analysis.csv",
    "balance_consistency_analysis.csv",
    "03_feature_and_leakage_assessment.md"
]:
    print(OUTPUT_DIR / filename)
