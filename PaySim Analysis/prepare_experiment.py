import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = "data/paysim/paysim.csv"
OUTPUT_DIR = Path("PaySim Analysis/reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

hourly = np.zeros((744, 2), dtype=np.int64)

for chunk in pd.read_csv(DATA_PATH, chunksize=250_000):
    grouped = chunk.groupby("step")["isFraud"].agg(
        transactions="size",
        fraud_cases="sum"
    )

    for step, row in grouped.iterrows():
        hourly[int(step), 0] += int(row["transactions"])
        hourly[int(step), 1] += int(row["fraud_cases"])

steps = pd.DataFrame({
    "step": np.arange(1, 744),
    "transactions": hourly[1:744, 0],
    "fraud_cases": hourly[1:744, 1]
})

steps["non_fraud_cases"] = (
    steps["transactions"] - steps["fraud_cases"]
)

# Candidate chronological boundaries.
candidates = {
    "50_25_25_time": (372, 558),
    "60_20_20_time": (446, 594),
    "70_15_15_time": (520, 631),
    "quarter_based": (372, 558)
}

rows = []

for candidate, (train_end, validation_end) in candidates.items():

    partitions = [
        ("train", 1, train_end),
        ("validation", train_end + 1, validation_end),
        ("test", validation_end + 1, 743)
    ]

    for partition, start, end in partitions:
        subset = steps[
            (steps["step"] >= start) &
            (steps["step"] <= end)
        ]

        transactions = int(subset["transactions"].sum())
        fraud = int(subset["fraud_cases"].sum())
        non_fraud = transactions - fraud

        rows.append({
            "candidate": candidate,
            "partition": partition,
            "start_step": start,
            "end_step": end,
            "transactions": transactions,
            "fraud_cases": fraud,
            "non_fraud_cases": non_fraud,
            "fraud_rate_pct": (
                fraud / transactions * 100 if transactions else 0
            ),
            "transaction_share_pct": (
                transactions / steps["transactions"].sum() * 100
            )
        })

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "chronological_split_candidates.csv",
    index=False
)

# A separate candidate based on cumulative transaction volume.
# Boundaries remain chronological; only the cut points are selected
# using cumulative transaction counts.
cumulative = steps["transactions"].cumsum()
total = int(steps["transactions"].sum())

volume_boundaries = {}

for fraction, name in [
    (0.70, "70_percent_volume"),
    (0.85, "85_percent_volume")
]:
    position = int(np.searchsorted(cumulative.values, total * fraction))
    volume_boundaries[name] = int(steps.iloc[position]["step"])

volume_rows = []

for candidate, (train_end, validation_end) in {
    "70_15_15_volume": (
        volume_boundaries["70_percent_volume"],
        volume_boundaries["85_percent_volume"]
    )
}.items():

    for partition, start, end in [
        ("train", 1, train_end),
        ("validation", train_end + 1, validation_end),
        ("test", validation_end + 1, 743)
    ]:
        subset = steps[
            (steps["step"] >= start) &
            (steps["step"] <= end)
        ]

        transactions = int(subset["transactions"].sum())
        fraud = int(subset["fraud_cases"].sum())

        volume_rows.append({
            "candidate": candidate,
            "partition": partition,
            "start_step": start,
            "end_step": end,
            "transactions": transactions,
            "fraud_cases": fraud,
            "non_fraud_cases": transactions - fraud,
            "fraud_rate_pct": (
                fraud / transactions * 100 if transactions else 0
            ),
            "transaction_share_pct": (
                transactions / total * 100
            )
        })

volume_df = pd.DataFrame(volume_rows)

volume_df.to_csv(
    OUTPUT_DIR / "volume_based_split_candidate.csv",
    index=False
)

all_results = pd.concat(
    [results, volume_df],
    ignore_index=True
)

# Create experiment design report.
report = [
    "# PaySim Chronological Experiment Preparation",
    "",
    "## 1. Objective",
    "",
    "This analysis evaluates possible chronological train, validation",
    "and test partitions before model development. No random shuffling",
    "is performed.",
    "",
    "## 2. Why chronological evaluation is necessary",
    "",
    "Previous analysis found substantial temporal variation in transaction",
    "volume and fraud prevalence. Random splitting could distribute",
    "transactions from similar time periods across all partitions and",
    "conceal temporal generalization problems.",
    "",
    "## 3. Candidate split comparison",
    "",
    "The following alternatives are evaluated:",
    "",
    "- 50/25/25 by simulation time",
    "- 60/20/20 by simulation time",
    "- 70/15/15 by simulation time",
    "- 70/15/15 by cumulative transaction volume",
    "",
    "All candidates preserve chronological order.",
    "",
    "| Candidate | Partition | Steps | Transactions | Fraud | Non-fraud | Fraud rate | Transaction share |",
    "|---|---|---:|---:|---:|---:|---:|---:|"
]

for _, row in all_results.iterrows():
    report.append(
        f"| {row['candidate']} | {row['partition']} | "
        f"{row['start_step']}-{row['end_step']} | "
        f"{row['transactions']:,} | {row['fraud_cases']:,} | "
        f"{row['non_fraud_cases']:,} | "
        f"{row['fraud_rate_pct']:.5f}% | "
        f"{row['transaction_share_pct']:.2f}% |"
    )

report += [
    "",
    "## 4. Split selection criteria",
    "",
    "A final split must be assessed using:",
    "",
    "1. Sufficient fraud examples in training, validation and test.",
    "2. Sufficient total observations in each partition.",
    "3. Strict chronological separation.",
    "4. Fraud prevalence differences between periods.",
    "5. The effect of temporal drift on model evaluation.",
    "6. Whether the final test set represents a meaningful future period.",
    "",
    "A split with a very small test partition may produce unstable",
    "performance estimates. A split with a radically different fraud",
    "prevalence may be a valuable stress test but must be interpreted",
    "as an out-of-time evaluation under distribution shift.",
    "",
    "No candidate should be selected solely because its class distribution",
    "is convenient or because it produces better model performance.",
    "",
    "## 5. Initial pre-transaction feature set",
    "",
    "- step",
    "- type",
    "- amount",
    "- oldbalanceOrg",
    "- oldbalanceDest",
    "",
    "## 6. Retrospective feature set",
    "",
    "The retrospective experiment may additionally include:",
    "",
    "- newbalanceOrig",
    "- newbalanceDest",
    "- Derived origin balance discrepancy",
    "- Derived destination balance discrepancy",
    "",
    "This feature set represents post-transaction analysis and must be",
    "evaluated separately from pre-transaction detection.",
    "",
    "## 7. Excluded fields",
    "",
    "- isFraud: target label only.",
    "- isFlaggedFraud: existing detection flag.",
    "- nameOrig and nameDest: raw identifiers excluded from the baseline.",
    "",
    "Account identifiers may be investigated separately for graph-based",
    "or behavioural modelling, with explicit entity leakage controls.",
    "",
    "## 8. Evaluation protocol",
    "",
    "- Fit preprocessing transformations on training data only.",
    "- Apply the fitted transformations to validation and test data.",
    "- Select model parameters and classification thresholds using",
    "  training and validation data only.",
    "- Do not use the test set for feature selection or threshold tuning.",
    "- Report PR-AUC, precision, recall, F1 and confusion matrix.",
    "- Report ROC-AUC as a secondary metric.",
    "- Evaluate performance at practical alert budgets.",
    "- Compare performance with and without the simulation step feature.",
    "",
    "## 9. Reproducibility",
    "",
    "Run from the repository root:",
    "",
    "```bash",
    'python "PaySim Analysis/prepare_experiment.py"',
    "```",
    "",
    "The script generates candidate split summaries without duplicating",
    "the large source dataset."
]

(OUTPUT_DIR / "04_experiment_preparation.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("=" * 85)
print("CHRONOLOGICAL SPLIT AUDIT COMPLETE")
print("=" * 85)

print("\nTIME-BASED CANDIDATES")
print(results.to_string(index=False))

print("\nVOLUME-BASED CANDIDATE")
print(volume_df.to_string(index=False))

print("\nGENERATED FILES")
print(OUTPUT_DIR / "chronological_split_candidates.csv")
print(OUTPUT_DIR / "volume_based_split_candidate.csv")
print(OUTPUT_DIR / "04_experiment_preparation.md")
