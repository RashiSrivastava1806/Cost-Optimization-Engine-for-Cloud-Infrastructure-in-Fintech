from pathlib import Path
import pandas as pd

REPORT_DIR = Path("PaySim Analysis/reports")

FILES = {
    "validation": REPORT_DIR / "09_transfer_validation_metrics.csv",
    "test": REPORT_DIR / "09_transfer_test_metrics.csv",
    "baseline": REPORT_DIR / "06_baseline_validation_metrics.csv",
}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} results: {path}\n"
            "Run the corresponding experiment before comparison."
        )

validation = pd.read_csv(FILES["validation"])
test = pd.read_csv(FILES["test"])
baseline = pd.read_csv(FILES["baseline"])

print("=" * 75)
print("CROSS-DOMAIN TRANSFERABILITY RESULTS")
print("=" * 75)

print("\nVALIDATION: FinOptiCloud-derived detection rules")
print(validation.to_string(index=False))

print("\nHELD-OUT TEST: FinOptiCloud-derived detection rules")
print(test.to_string(index=False))

print("\nPAYSim SUPERVISED BASELINE: validation")
print(baseline.to_string(index=False))

print("\n" + "=" * 75)
print("COMPARISON NOTES")
print("=" * 75)
print(
    "The FinOptiCloud-derived rules are evaluated as anomaly-screening "
    "methods against PaySim's isFraud labels."
)
print(
    "The Random Forest is a separately trained supervised fraud classifier. "
    "It is not a transferred FinOptiCloud detector."
)
print(
    "PaySim fraud labels are used as an evaluation proxy; fraud and "
    "anomalies are not interchangeable concepts."
)
print(
    "Do not interpret retrospective features or supervised classifier "
    "performance as evidence of direct anomaly-detector transfer."
)
