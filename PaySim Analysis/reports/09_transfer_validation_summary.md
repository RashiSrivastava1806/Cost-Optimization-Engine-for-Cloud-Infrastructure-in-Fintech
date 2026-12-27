# PaySim Cross-Domain Transfer — Validation Results

The detector flags are compared with PaySim's isFraud label. This measures overlap with simulated fraud, not every possible type of anomaly.

| Detector | Alerts | Anomaly rate | Precision | Recall | F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Statistical_Anomaly_Flag | 298,862 | 30.4832% | 0.001168 | 0.618794 | 0.002331 | 298,513 | 215 |
| Adapted_Contextual_Flag | 443,481 | 45.2340% | 0.000690 | 0.542553 | 0.001378 | 443,175 | 258 |
| Combined_Anomaly_Flag | 591,146 | 60.2954% | 0.000621 | 0.650709 | 0.001240 | 590,779 | 197 |

## Interpretation cautions

- The original cloud contextual detector requires CPU and memory utilization; these are absent from PaySim.
- The adapted contextual detector uses transaction-type median amount.
- A high transaction amount does not automatically imply fraud.
- Statistical outliers are not necessarily fraudulent.
- PaySim is synthetic, limiting real-world conclusions.
- Precision depends on fraud prevalence.