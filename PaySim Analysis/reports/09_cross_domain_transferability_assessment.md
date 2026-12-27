# Cross-Domain Transferability Assessment

## 1. Objective

This experiment evaluates whether selected statistical and contextual principles from FinOptiCloud's cloud anomaly detection methodology can be applied to the PaySim synthetic financial transaction dataset.

## 2. Methodological distinction

FinOptiCloud uses statistical IQR and Z-score screening together with contextual logic involving low CPU/memory utilization and high cost relative to a service benchmark.

PaySim does not contain CPU or memory utilization. Therefore, the original contextual rule cannot be reproduced unchanged.

## 3. Experiments

- Statistical: IQR and Z-score screening on amount, oldbalanceOrg and oldbalanceDest.
- Adapted contextual: amount compared with the training median for its transaction type.
- Combined: statistical OR adapted contextual flag.

## 4. Validation results

| Detector | Precision | Recall | F1 | Alerts |
|---|---:|---:|---:|---:|
| Statistical_Anomaly_Flag | 0.001168 | 0.618794 | 0.002331 | 298,862 |
| Adapted_Contextual_Flag | 0.000690 | 0.542553 | 0.001378 | 443,481 |
| Combined_Anomaly_Flag | 0.000621 | 0.650709 | 0.001240 | 591,146 |

## 5. Held-out test results

| Detector | Precision | Recall | F1 | Alerts |
|---|---:|---:|---:|---:|
| Statistical_Anomaly_Flag | 0.009488 | 0.640290 | 0.018698 | 270,354 |
| Adapted_Contextual_Flag | 0.006124 | 0.572391 | 0.012118 | 374,438 |
| Combined_Anomaly_Flag | 0.005201 | 0.672491 | 0.010322 | 517,971 |

## 6. Transferability interpretation

The IQR and Z-score procedures are mathematically portable to compatible numerical features. Their usefulness for fraud identification must be judged from the observed results.

The original contextual rule is not directly transferable because PaySim lacks the resource-utilization measurements on which that rule depends.

The transaction-type median rule is an adaptation, not an unchanged transfer of the original contextual detector.

## 7. Limitations

- PaySim is synthetic rather than a real banking dataset.
- Fraud labels identify simulated fraud, not every possible anomaly.
- Monetary values and transaction types have different meanings from cloud costs and services.
- The detector does not use fraud labels to fit thresholds, but evaluation uses the available labels.
- The contextual ratio threshold is a heuristic, not a fraud-optimized threshold.
- Results do not establish direct transfer of the complete FinOptiCloud system.

## 8. Conclusion

This experiment distinguishes transferable statistical procedures from domain-specific contextual assumptions. Successful application of IQR or Z-score screening would support feature-level methodological portability, not universal anomaly detection or direct transfer of the complete FinOptiCloud detector.

The PaySim Random Forest is a separate supervised baseline and is not treated as a transferred FinOptiCloud model.