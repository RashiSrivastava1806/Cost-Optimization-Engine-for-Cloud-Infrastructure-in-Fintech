from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

rows = [
    {
        "FinOptiCloud_Feature": "Total_Cost_INR",
        "PaySim_Feature": "amount",
        "Compatibility": "Adaptable",
        "Explanation": "Both are monetary quantities, but cloud expenditure and transaction value have different meanings.",
    },
    {
        "FinOptiCloud_Feature": "Usage_Quantity",
        "PaySim_Feature": "No direct equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "PaySim does not provide cloud resource consumption quantities.",
    },
    {
        "FinOptiCloud_Feature": "CPU_Utilization",
        "PaySim_Feature": "No equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "PaySim does not contain CPU utilization measurements.",
    },
    {
        "FinOptiCloud_Feature": "Memory_Utilization",
        "PaySim_Feature": "No equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "PaySim does not contain memory utilization measurements.",
    },
    {
        "FinOptiCloud_Feature": "Network_Inbound_Data_Bytes",
        "PaySim_Feature": "No direct equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "Transaction records do not provide equivalent cloud network telemetry.",
    },
    {
        "FinOptiCloud_Feature": "Network_Outbound_Data_Bytes",
        "PaySim_Feature": "No direct equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "Transaction records do not provide equivalent cloud network telemetry.",
    },
    {
        "FinOptiCloud_Feature": "Cost_per_Hour",
        "PaySim_Feature": "No direct equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "The available transaction records do not represent cloud resource cost over time.",
    },
    {
        "FinOptiCloud_Feature": "Cost_per_Usage_Unit",
        "PaySim_Feature": "No direct equivalent",
        "Compatibility": "Not transferable",
        "Explanation": "PaySim does not contain the corresponding resource usage denominator.",
    },
    {
        "FinOptiCloud_Feature": "Service_Name",
        "PaySim_Feature": "type",
        "Compatibility": "Adaptable grouping",
        "Explanation": "Transaction type can define groups, but it is not semantically equivalent to a cloud service.",
    },
    {
        "FinOptiCloud_Feature": "Service_Median_Cost",
        "PaySim_Feature": "Median amount by transaction type",
        "Compatibility": "Adaptable benchmark",
        "Explanation": "A training-only transaction-type median can provide a contextual amount benchmark.",
    },
    {
        "FinOptiCloud_Feature": "Resource_ID",
        "PaySim_Feature": "nameOrig / nameDest",
        "Compatibility": "Not directly transferable",
        "Explanation": "These are transaction participant identifiers with different entity semantics.",
    },
    {
        "FinOptiCloud_Feature": "Usage_Start_Date",
        "PaySim_Feature": "step",
        "Compatibility": "Partially adaptable",
        "Explanation": "Both provide temporal information, but step is an integer simulation time index rather than a timestamp.",
    },
]

df = pd.DataFrame(rows)

csv_path = REPORTS / "09_feature_compatibility.csv"
md_path = REPORTS / "09_feature_compatibility.md"

df.to_csv(csv_path, index=False)

lines = [
    "# FinOptiCloud–PaySim Feature Compatibility Assessment",
    "",
    "This assessment identifies which FinOptiCloud features have meaningful PaySim counterparts.",
    "",
    "| FinOptiCloud feature | PaySim feature | Compatibility | Explanation |",
    "|---|---|---|---|",
]

for row in rows:
    explanation = row["Explanation"].replace("|", "\\|")
    lines.append(
        f'| {row["FinOptiCloud_Feature"]} '
        f'| {row["PaySim_Feature"]} '
        f'| {row["Compatibility"]} '
        f'| {explanation} |'
    )

lines.extend([
    "",
    "## Interpretation",
    "",
    "The statistical IQR and Z-score procedures can be applied to compatible numerical PaySim variables.",
    "The cloud-specific contextual rule cannot be reproduced unchanged because PaySim has no CPU or memory utilization measurements.",
    "Transaction type and transaction amount provide a possible adapted contextual screening rule, but they are not equivalent to cloud service and cost.",
    "",
    "This mapping establishes feature-level compatibility, not proof of detector transferability.",
])

md_path.write_text("\n".join(lines), encoding="utf-8")

print("Feature compatibility assessment created.")
print(csv_path)
print(md_path)
print("\nCompatibility summary:")
print(df["Compatibility"].value_counts().to_string())
