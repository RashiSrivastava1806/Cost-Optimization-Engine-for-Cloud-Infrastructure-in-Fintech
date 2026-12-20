import gzip
from pathlib import Path

import pandas as pd

SOURCE = Path("data/paysim/paysim.csv")
OUTPUT = Path("data/paysim/processed")
REPORTS = Path("PaySim Analysis/reports")

CHUNK_SIZE = 250_000

# Pre-transaction features only, plus the target label.
FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud",
]

PARTITIONS = {
    "train": (1, 323),
    "validation": (324, 378),
    "test": (379, 743),
}

EXPECTED = {
    "train": {"transactions": 4_463_587, "fraud": 3_643},
    "validation": {"transactions": 980_416, "fraud": 564},
    "test": {"transactions": 918_617, "fraud": 4_006},
}

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE}")

# Remove previous generated files so reruns cannot append duplicate rows.
handles = {}
paths = {}
for name in PARTITIONS:
    path = OUTPUT / f"paysim_{name}.csv.gz"
    if path.exists():
        path.unlink()
    paths[name] = path
    handles[name] = gzip.open(path, "wt", newline="", encoding="utf-8")

stats = {
    name: {
        "transactions": 0,
        "fraud_cases": 0,
        "min_step": None,
        "max_step": None,
        "steps_seen": set(),
    }
    for name in PARTITIONS
}

try:
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            SOURCE,
            usecols=FEATURE_COLUMNS,
            chunksize=CHUNK_SIZE
        ),
        start=1
    ):
        for name, (start_step, end_step) in PARTITIONS.items():
            subset = chunk[
                chunk["step"].between(start_step, end_step)
            ]

            if subset.empty:
                continue

            subset.to_csv(
                handles[name],
                index=False,
                header=(stats[name]["transactions"] == 0)
            )

            current = stats[name]
            current["transactions"] += len(subset)
            current["fraud_cases"] += int(subset["isFraud"].sum())
            current["min_step"] = min(
                start_step if current["min_step"] is None
                else current["min_step"],
                int(subset["step"].min())
            )
            current["max_step"] = max(
                end_step if current["max_step"] is None
                else current["max_step"],
                int(subset["step"].max())
            )
            current["steps_seen"].update(
                subset["step"].unique().tolist()
            )

        if chunk_number % 5 == 0:
            print(f"Processed {chunk_number} chunks...")

finally:
    for handle in handles.values():
        handle.close()

# Verify generated partitions against the previous split audit.
manifest = []

for name, (start_step, end_step) in PARTITIONS.items():
    current = stats[name]
    expected = EXPECTED[name]

    transactions = current["transactions"]
    fraud = current["fraud_cases"]
    non_fraud = transactions - fraud

    if transactions != expected["transactions"]:
        raise ValueError(
            f"{name}: expected {expected['transactions']:,} rows, "
            f"found {transactions:,}"
        )

    if fraud != expected["fraud"]:
        raise ValueError(
            f"{name}: expected {expected['fraud']:,} fraud cases, "
            f"found {fraud:,}"
        )

    manifest.append({
        "partition": name,
        "start_step": start_step,
        "end_step": end_step,
        "transactions": transactions,
        "fraud_cases": fraud,
        "non_fraud_cases": non_fraud,
        "fraud_rate_pct": fraud / transactions * 100,
        "unique_steps": len(current["steps_seen"]),
        "output_file": str(paths[name]),
    })

manifest_df = pd.DataFrame(manifest)

if manifest_df["transactions"].sum() != 6_362_620:
    raise ValueError("Total partition row count does not match source audit.")

if manifest_df["fraud_cases"].sum() != 8_213:
    raise ValueError("Total fraud count does not match source audit.")

manifest_path = REPORTS / "05_partition_manifest.csv"
manifest_df.to_csv(manifest_path, index=False)

print("\n" + "=" * 85)
print("PARTITION CREATION AND VALIDATION COMPLETE")
print("=" * 85)
print(manifest_df.to_string(index=False))
print(f"\nManifest saved: {manifest_path}")
print(f"Partition files saved under: {OUTPUT}")
print("\nAll expected row and fraud counts match the previous audit.")
