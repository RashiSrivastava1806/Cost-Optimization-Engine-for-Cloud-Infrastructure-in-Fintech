import pandas as pd

DATA_PATH = "data/paysim/paysim.csv"
CHUNK_SIZE = 250_000

total_rows = 0
fraud_counts = {0: 0, 1: 0}
type_counts = {}
type_fraud = {}
flag_counts = {}
amount_stats = {
    0: {"count": 0, "sum": 0.0},
    1: {"count": 0, "sum": 0.0}
}
step_min = float("inf")
step_max = float("-inf")
missing_counts = None

for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK_SIZE):

    total_rows += len(chunk)

    if missing_counts is None:
        missing_counts = chunk.isna().sum()

    fraud_counts_chunk = chunk["isFraud"].value_counts()
    for label, count in fraud_counts_chunk.items():
        fraud_counts[int(label)] += int(count)

    for transaction_type, group in chunk.groupby("type"):
        type_counts[transaction_type] = (
            type_counts.get(transaction_type, 0) + len(group)
        )
        type_fraud[transaction_type] = (
            type_fraud.get(transaction_type, 0)
            + int(group["isFraud"].sum())
        )

    for flag, count in chunk["isFlaggedFraud"].value_counts().items():
        flag_counts[int(flag)] = flag_counts.get(int(flag), 0) + int(count)

    for label, group in chunk.groupby("isFraud"):
        amount_stats[int(label)]["count"] += len(group)
        amount_stats[int(label)]["sum"] += group["amount"].sum()

    step_min = min(step_min, chunk["step"].min())
    step_max = max(step_max, chunk["step"].max())

fraud_total = fraud_counts[1]
fraud_rate = fraud_total / total_rows * 100

print("=" * 70)
print("PAYSIM DATASET PROFILE")
print("=" * 70)
print("Total transactions:", f"{total_rows:,}")
print("Non-fraud transactions:", f"{fraud_counts[0]:,}")
print("Fraud transactions:", f"{fraud_total:,}")
print("Fraud prevalence:", f"{fraud_rate:.5f}%")
print("Step range:", step_min, "to", step_max)

print("\nTRANSACTION TYPES")
for name, count in sorted(type_counts.items()):
    fraud = type_fraud[name]
    print(
        f"{name:12} {count:>12,} transactions | "
        f"{fraud:>7,} fraud | "
        f"{fraud / count * 100:.5f}% fraud rate"
    )

print("\nFRAUD FLAG DISTRIBUTION")
for flag, count in sorted(flag_counts.items()):
    print(f"isFlaggedFraud={flag}: {count:,}")

print("\nMEAN TRANSACTION AMOUNT")
for label, stats in amount_stats.items():
    mean = stats["sum"] / stats["count"]
    print(f"isFraud={label}: {mean:,.2f}")

print("\nMISSING VALUES")
if missing_counts is not None:
    print(missing_counts.to_string())

print("\nPROFILE COMPLETE")
