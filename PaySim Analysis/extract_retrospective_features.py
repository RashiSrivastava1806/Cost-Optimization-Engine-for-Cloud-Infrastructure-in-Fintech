
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_FILE = BASE_DIR / "data" / "paysim" / "paysim.csv"
OUTPUT_DIR = BASE_DIR / "data" / "paysim" / "processed"

TRAIN_OUTPUT = OUTPUT_DIR / "paysim_train_retrospective.csv.gz"
VALIDATION_OUTPUT = OUTPUT_DIR / "paysim_validation_retrospective.csv.gz"

CHUNK_SIZE = 250_000

COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    # Prevent old results from being accidentally appended.
    for output_file in [TRAIN_OUTPUT, VALIDATION_OUTPUT]:
        if output_file.exists():
            output_file.unlink()

    train_rows = 0
    validation_rows = 0

    train_fraud = 0
    validation_fraud = 0

    train_first_write = True
    validation_first_write = True

    print("Starting chunk-based extraction...")

    reader = pd.read_csv(
        SOURCE_FILE,
        usecols=COLUMNS,
        chunksize=CHUNK_SIZE
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        train_chunk = chunk[
            chunk["step"].between(1, 323)
        ]

        validation_chunk = chunk[
            chunk["step"].between(324, 378)
        ]

        if not train_chunk.empty:

            train_chunk.to_csv(
                TRAIN_OUTPUT,
                index=False,
                mode="wt" if train_first_write else "at",
                header=train_first_write,
                compression="gzip"
            )

            train_first_write = False

            train_rows += len(train_chunk)
            train_fraud += int(train_chunk["isFraud"].sum())

        if not validation_chunk.empty:

            validation_chunk.to_csv(
                VALIDATION_OUTPUT,
                index=False,
                mode="wt" if validation_first_write else "at",
                header=validation_first_write,
                compression="gzip"
            )

            validation_first_write = False

            validation_rows += len(validation_chunk)
            validation_fraud += int(validation_chunk["isFraud"].sum())

        print(
            f"Processed chunk {chunk_number} | "
            f"Train rows: {train_rows:,} | "
            f"Validation rows: {validation_rows:,}"
        )

    print("\nEXTRACTION SUMMARY")

    print("Training rows:", f"{train_rows:,}")
    print("Training fraud:", f"{train_fraud:,}")

    print("Validation rows:", f"{validation_rows:,}")
    print("Validation fraud:", f"{validation_fraud:,}")

    # Verify against the original partition files.
    train_partition = pd.read_csv(
        OUTPUT_DIR / "paysim_train.csv.gz",
        usecols=["isFraud"]
    )

    validation_partition = pd.read_csv(
        OUTPUT_DIR / "paysim_validation.csv.gz",
        usecols=["isFraud"]
    )

    checks = {
        "Training row count": (
            train_rows == len(train_partition)
        ),
        "Training fraud count": (
            train_fraud == int(train_partition["isFraud"].sum())
        ),
        "Validation row count": (
            validation_rows == len(validation_partition)
        ),
        "Validation fraud count": (
            validation_fraud == int(validation_partition["isFraud"].sum())
        )
    }

    print("\nVERIFICATION")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError(
            "Extraction verification failed. "
            "Do not proceed to model comparison."
        )

    print("\nRetrospective feature extraction completed.")


if __name__ == "__main__":
    main()
