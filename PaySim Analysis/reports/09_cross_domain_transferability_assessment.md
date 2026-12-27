# FinOptiCloud to PaySim: Cross-Domain Transferability Assessment

## 1. Objective

This experiment evaluates whether the statistical anomaly-screening methodology developed in FinOptiCloud can identify suspicious patterns in a different domain: synthetic financial transactions from PaySim.

The objective is to test methodological transferability, not to claim that cloud-cost anomalies and financial fraud are the same problem.

PaySim's `isFraud` label is used as an evaluation proxy. Fraud and anomalies are related concepts, but they are not interchangeable.

## 2. Source methodology

The original FinOptiCloud detector uses:

- Interquartile range (IQR) bounds with a multiplier of 1.5.
- Absolute Z-score threshold of 3.0.
- Contextual checks involving utilization and relative service cost.
- Training-derived statistical thresholds and service-level benchmarks.

The original cloud features include total cost, usage quantity, CPU utilization, memory utilization, network usage, cost per hour, and cost per usage unit.

PaySim does not contain equivalent cloud-resource utilization or service-cost fields. Consequently, the original contextual detector cannot be reproduced directly.

## 3. Cross-domain feature adaptation

The PaySim experiment uses the following numerical transaction features for statistical screening:

- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

The contextual adaptation uses transaction type and training-derived transaction-type amount benchmarks.

This adaptation is not equivalent to comparing cloud cost against CPU or memory utilization. It tests whether a relative transaction-size heuristic can provide useful screening signals.

The target label `isFraud` is used only for evaluation, not as a detector input.

Post-transaction balances, `isFlaggedFraud`, and raw account identifiers are excluded from this experiment.

## 4. Experimental protocol

Chronological partitions:

| Partition | Transactions | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|
| Training | 4,463,587 | 3,643 | 0.081616% |
| Validation | 980,416 | 564 | 0.057527% |
| Held-out test | 918,617 | 4,006 | 0.436090% |

Statistical thresholds and contextual benchmarks were fitted using training data only.

The validation partition was used for evaluation. The detector was then applied to the held-out test partition using frozen training-derived thresholds and benchmarks.

No test-label-based threshold tuning was performed.

## 5. Validation results

| Detector | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Statistical | 298,862 | 0.1168% | 61.88% | 0.002331 |
| Adapted contextual | 443,481 | 0.0690% | 54.26% | 0.001378 |
| Combined | 591,146 | 0.0621% | 65.07% | 0.001240 |

The statistical detector identified 349 of 564 fraud cases.

The combined detector identified 367 cases, but generated 590,779 false positives.

The high alert volume demonstrates that the transferred rules do not distinguish fraudulent transactions from legitimate transactions effectively.

## 6. Held-out test results

| Detector | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Statistical | 270,354 | 0.9488% | 64.03% | 0.018698 |
| Adapted contextual | 374,438 | 0.6124% | 57.24% | 0.012118 |
| Combined | 517,971 | 0.5201% | 67.25% | 0.010322 |

The statistical detector identified 2,565 of 4,006 fraud cases, while producing 267,789 false positives.

The combined detector identified 2,694 fraud cases but generated 515,277 false positives.

The statistical detector provided a better precision-recall balance than the combined rule in this experiment. The combined rule increased recall at the cost of substantially more alerts and lower precision.

## 7. Comparison with supervised PaySim baselines

The following models are separate PaySim-trained supervised classifiers. They are not transferred FinOptiCloud detectors.

### Validation comparison

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic SGD | 0.5080% | 98.40% | 0.010108 | 0.055378 |
| Random Forest | 77.78% | 44.68% | 0.567568 | 0.526115 |

At the 0.5 threshold, the Random Forest generated 324 alerts, including 252 true positives and 72 false positives.

The transferred statistical detector generated 298,862 validation alerts, including 349 true positives and 298,513 false positives.

These results show that domain-specific supervised learning is substantially more effective for this PaySim fraud-classification task than applying the transferred screening rules unchanged.

### Held-out Random Forest reference

The previously evaluated Random Forest, using a frozen threshold of 0.6, achieved:

- PR-AUC: 0.702863
- ROC-AUC: 0.993108
- Precision: 97.78%
- Recall: 46.18%
- F1: 0.627331
- True positives: 1,850
- False positives: 42

This is a separate supervised experiment and should not be presented as direct transfer of the original FinOptiCloud detector.

## 8. Interpretation

Three findings emerge:

1. **Partial signal transfer:** Statistical rules identify a meaningful proportion of PaySim fraud cases, achieving 64.03% recall on the held-out test set.

2. **Poor alert efficiency:** The statistical detector flags approximately 29.43% of test transactions. Its precision is below 1%, showing that many legitimate transactions are incorrectly flagged.

3. **Contextual mismatch:** The original cloud detector relies on utilization and relative service cost. Transaction type and relative transaction amount are imperfect substitutes, so the adapted contextual rule cannot preserve the original domain meaning.

The results indicate that numerical outlier detection can transfer some screening signal across domains, but useful operational performance requires domain-aware features, contextual information, and calibration.

## 9. Limitations

- PaySim is a synthetic transaction dataset, not real banking transaction data.
- Fraud labels are not a universal ground truth for anomalies.
- The feature mapping is approximate because the two domains describe different operational processes.
- Transaction amounts and balances are highly skewed, which can affect IQR and Z-score behaviour.
- The contextual rule is adapted rather than an exact reproduction of the original cloud-utilization rule.
- The test partition has a higher fraud prevalence than the validation partition (0.436090% versus 0.057527%). Precision and PR-AUC are sensitive to prevalence.
- The supervised Random Forest comparison is a separate experiment, not evidence of anomaly-detector transfer.

## 10. Conclusion

The FinOptiCloud-derived statistical screening methodology demonstrates partial cross-domain signal transfer to PaySim, but its alert efficiency is poor.

On the held-out test partition, the statistical detector achieved 64.03% fraud recall with 0.9488% precision. The combined detector increased recall to 67.25%, but flagged more than half of all transactions.

Therefore, the experiment does not establish direct or operationally effective transfer of the original cloud anomaly detector to financial fraud detection.

It demonstrates a more limited finding: statistical outlier-screening principles can identify suspicious observations in another domain, but their effectiveness depends on feature compatibility, domain context, and recalibration.

The PaySim experiments should be presented as a cross-domain stress test of the anomaly-screening methodology, not as proof that FinOptiCloud is a production-ready fraud detector.
