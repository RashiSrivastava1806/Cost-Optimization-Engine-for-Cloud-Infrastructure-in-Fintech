# PaySim Cross-Domain Transfer — Test Results

The detector flags are compared with PaySim's isFraud label. This measures overlap with simulated fraud, not every possible type of anomaly.

| Detector | Alerts | Anomaly rate | Precision | Recall | F1 | False positives | False negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Statistical_Anomaly_Flag | 270,354 | 29.4305% | 0.009488 | 0.640290 | 0.018698 | 267,789 | 1,441 |
| Adapted_Contextual_Flag | 374,438 | 40.7611% | 0.006124 | 0.572391 | 0.012118 | 372,145 | 1,713 |
| Combined_Anomaly_Flag | 517,971 | 56.3860% | 0.005201 | 0.672491 | 0.010322 | 515,277 | 1,312 |

## Interpretation cautions

- The original cloud contextual detector requires CPU and memory utilization; these are absent from PaySim.
- The adapted contextual detector uses transaction-type median amount.
- A high transaction amount does not automatically imply fraud.
- Statistical outliers are not necessarily fraudulent.
- PaySim is synthetic, limiting real-world conclusions.
- Precision depends on fraud prevalence.