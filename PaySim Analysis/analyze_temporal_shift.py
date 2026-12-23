
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "paysim" / "processed"
REPORT_DIR = Path(__file__).resolve().parent / "reports"

TRAIN_FILE = DATA_DIR / "paysim_train.csv.gz"
VALIDATION_FILE = DATA_DIR / "paysim_validation.csv.gz"


def main():

    print("Loading partitions...")

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    train["partition"] = "train"
    validation["partition"] = "validation"

    combined = pd.concat(
        [train, validation],
        ignore_index=True
    )

    print("\nCalculating step-level statistics...")

    step_stats = (
        combined.groupby(["partition", "step"])
        .agg(
            transactions=("isFraud", "size"),
            fraud_cases=("isFraud", "sum")
        )
        .reset_index()
    )

    step_stats["non_fraud_cases"] = (
        step_stats["transactions"] - step_stats["fraud_cases"]
    )

    step_stats["fraud_prevalence_pct"] = (
        step_stats["fraud_cases"]
        / step_stats["transactions"]
    ) * 100

    step_stats["fraud_share_pct"] = (
        step_stats["fraud_cases"]
        / step_stats.groupby("partition")["fraud_cases"]
        .transform("sum").replace(0, np.nan)
    ) * 100

    step_stats.to_csv(
        REPORT_DIR / "08_step_level_temporal_analysis.csv",
        index=False
    )

    print("\nPARTITION SUMMARY")

    summary = (
        combined.groupby("partition")
        .agg(
            transactions=("isFraud", "size"),
            fraud_cases=("isFraud", "sum"),
            steps=("step", "nunique"),
            start_step=("step", "min"),
            end_step=("step", "max")
        )
        .reset_index()
    )

    summary["fraud_prevalence_pct"] = (
        summary["fraud_cases"]
        / summary["transactions"]
    ) * 100

    print(summary.to_string(index=False))

    print("\nFRAUD-HEAVY STEPS (PREVALENCE >= 1%)")

    fraud_heavy = step_stats[
        (step_stats["fraud_cases"] > 0)
        & (step_stats["fraud_prevalence_pct"] >= 1)
    ].sort_values(
        "fraud_prevalence_pct",
        ascending=False
    )

    print(fraud_heavy.head(20).to_string(index=False))

    print("\nLOW-VOLUME STEPS WITH FRAUD (<= 100 TRANSACTIONS)")

    low_volume = step_stats[
        (step_stats["transactions"] <= 100)
        & (step_stats["fraud_cases"] > 0)
    ].sort_values(
        "fraud_prevalence_pct",
        ascending=False
    )

    print(low_volume.head(20).to_string(index=False))

    print("\nTEMPORAL ANALYSIS SAVED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
