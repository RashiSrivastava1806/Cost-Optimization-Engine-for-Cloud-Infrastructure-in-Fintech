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
        fraud="sum"
    )

    for step, row in grouped.iterrows():
        hourly[int(step), 0] += int(row["transactions"])
        hourly[int(step), 1] += int(row["fraud"])

df = pd.DataFrame({
    "step": np.arange(1, 744),
    "transactions": hourly[1:744, 0],
    "fraud_cases": hourly[1:744, 1]
})

df["non_fraud_cases"] = df["transactions"] - df["fraud_cases"]
df["fraud_rate_pct"] = (
    df["fraud_cases"] / df["transactions"] * 100
)

df["day"] = ((df["step"] - 1) // 24) + 1

daily = df.groupby("day").agg(
    transactions=("transactions", "sum"),
    fraud_cases=("fraud_cases", "sum")
).reset_index()

daily["fraud_rate_pct"] = (
    daily["fraud_cases"] / daily["transactions"] * 100
)

df.to_csv(OUTPUT_DIR / "hourly_distribution.csv", index=False)
daily.to_csv(OUTPUT_DIR / "daily_distribution.csv", index=False)

# Identify low-volume, fraud-heavy hourly steps.
condition = (
    (df["transactions"] < 1000) &
    (df["fraud_rate_pct"] >= 50)
)

runs = []
start = None
previous = None

for step, qualifies in zip(df["step"], condition):
    if qualifies:
        if start is None:
            start = int(step)
        previous = int(step)
    elif start is not None:
        runs.append((start, previous))
        start = None

if start is not None:
    runs.append((start, previous))

intervals = []

for start, end in runs:
    segment = df[
        (df["step"] >= start) &
        (df["step"] <= end)
    ]

    intervals.append({
        "start_step": start,
        "end_step": end,
        "duration_hours": end - start + 1,
        "transactions": int(segment["transactions"].sum()),
        "fraud_cases": int(segment["fraud_cases"].sum())
    })

interval_df = pd.DataFrame(intervals)
interval_df.to_csv(
    OUTPUT_DIR / "low_volume_fraud_intervals.csv",
    index=False
)

total_transactions = int(df["transactions"].sum())
total_fraud = int(df["fraud_cases"].sum())

all_fraud = df[
    (df["transactions"] > 0) &
    (df["fraud_cases"] == df["transactions"])
]

report = [
    "# PaySim Temporal Distribution Analysis",
    "",
    "## 1. Method",
    "",
    "The dataset was processed in chunks and aggregated by hourly simulation step.",
    "Daily groups use 24 consecutive steps, with day 1 beginning at step 1.",
    "",
    "## 2. Overall temporal coverage",
    "",
    f"- Hourly steps: {len(df):,}",
    f"- Days represented: {len(daily):,}",
    f"- Transactions: {total_transactions:,}",
    f"- Fraud cases: {total_fraud:,}",
    f"- Overall fraud prevalence: {total_fraud / total_transactions * 100:.5f}%",
    "",
    "## 3. Low-volume hourly steps",
    "",
    "| Volume threshold | Steps | Transactions | Fraud cases | Aggregate fraud rate |",
    "|---|---:|---:|---:|---:|"
]

for threshold in [100, 500, 1000, 5000, 10000]:
    subset = df[df["transactions"] < threshold]
    transactions = int(subset["transactions"].sum())
    fraud = int(subset["fraud_cases"].sum())
    rate = fraud / transactions * 100 if transactions else 0

    report.append(
        f"| Fewer than {threshold:,} | {len(subset)} | "
        f"{transactions:,} | {fraud:,} | {rate:.5f}% |"
    )

report += [
    "",
    "## 4. Hourly steps with 100% fraud",
    "",
    f"- Number of steps: {len(all_fraud):,}",
    f"- Transactions in these steps: {int(all_fraud['transactions'].sum()):,}",
    f"- Fraud cases in these steps: {int(all_fraud['fraud_cases'].sum()):,}",
    "",
    "A 100% rate in a step with only a handful of transactions is not",
    "equivalent to a large-scale fraud event. Volume must be considered",
    "alongside fraud rate.",
    "",
    "## 5. Consecutive low-volume, fraud-heavy intervals",
    "",
    "Criteria: fewer than 1,000 transactions per hour and fraud rate of at least 50%.",
    "",
    "| Start step | End step | Duration (hours) | Transactions | Fraud cases |",
    "|---:|---:|---:|---:|---:|"
]

for item in intervals:
    report.append(
        f"| {item['start_step']} | {item['end_step']} | "
        f"{item['duration_hours']} | {item['transactions']:,} | "
        f"{item['fraud_cases']:,} |"
    )

report += [
    "",
    "## 6. Interpretation and risks",
    "",
    "The hourly distribution is highly irregular. Many low-volume steps",
    "have unusually high fraud prevalence, including long consecutive",
    "runs of steps in which every observed transaction is labelled fraud.",
    "",
    "This is consistent with strong temporal structure in the synthetic",
    "data-generation process. It creates a risk that a model could learn",
    "time-period shortcuts rather than transaction-level fraud behaviour.",
    "",
    "The distribution also changes substantially over the simulation:",
    "daily transaction volume falls sharply in later periods, while fraud",
    "prevalence rises. This must be considered when constructing validation",
    "and test sets.",
    "",
    "## 7. Modelling implications",
    "",
    "- Do not use random splitting as the only evaluation strategy.",
    "- Use chronological validation and inspect class counts in every split.",
    "- Do not interpret time-based predictive performance as proof of",
    "  generalizable fraud detection.",
    "- Compare models with and without the simulation step feature.",
    "- Evaluate transaction-level precision and recall, not only aggregate",
    "  hourly fraud rates.",
    "- Keep the final test period untouched during model selection.",
    "",
    "## 8. Reproducibility",
    "",
    "Run from the repository root:",
    "",
    "```bash",
    'python "PaySim Analysis/temporal_analysis.py"',
    "```",
    "",
    "The script generates hourly, daily and low-volume interval CSV files",
    "alongside this report."
]

(OUTPUT_DIR / "02_temporal_analysis.md").write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("TEMPORAL ANALYSIS COMPLETE")
print("Total transactions:", f"{total_transactions:,}")
print("Total fraud cases:", f"{total_fraud:,}")
print("Hourly steps:", len(df))
print("Daily groups:", len(daily))
print("100%-fraud steps:", len(all_fraud))
print("Transactions in 100%-fraud steps:",
      f"{int(all_fraud['transactions'].sum()):,}")
print("Low-volume fraud-heavy intervals:", len(intervals))
print("\nGenerated:")
print(OUTPUT_DIR / "hourly_distribution.csv")
print(OUTPUT_DIR / "daily_distribution.csv")
print(OUTPUT_DIR / "low_volume_fraud_intervals.csv")
print(OUTPUT_DIR / "02_temporal_analysis.md")
