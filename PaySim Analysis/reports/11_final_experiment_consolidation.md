# FinOptiCloud Cross-Domain Evaluation: Final Experiment Report

## 1. Executive Summary

This experiment evaluates the transferability of FinOptiCloud's anomaly-screening methodology to PaySim, a synthetic financial transaction dataset.

The work progressed through dataset profiling, temporal analysis, feature compatibility assessment, chronological partitioning, supervised baseline modelling, retrospective feature analysis, cross-domain anomaly screening, false-positive diagnostics, and domain-specific calibration.

Three distinct experimental outcomes must be separated:

1. The original FinOptiCloud statistical anomaly-screening methodology identified a meaningful proportion of PaySim fraud cases, but generated an excessive number of false positives.
2. A separately trained PaySim Random Forest classifier achieved substantially better precision, but this is supervised domain-specific modelling rather than direct transfer of FinOptiCloud.
3. A newly investigated origin-balance equality rule achieved 100% precision and 97.1543% recall on the held-out PaySim test partition. This is a PaySim-specific finding, not a modification or successful transfer of the original cloud detector.

The results demonstrate why cross-domain evaluation requires feature compatibility analysis, leakage controls, chronological testing, and domain-aware interpretation.

## 2. Experimental Objectives

The experiment was designed to:

- Evaluate whether FinOptiCloud's statistical anomaly-screening principles identify suspicious patterns in a different domain.
- Examine whether cloud-oriented features have meaningful equivalents in financial transaction data.
- Assess the effects of temporal patterns and feature availability.
- Establish supervised PaySim baselines for comparison.
- Diagnose false positives produced by transferred anomaly rules.
- Investigate whether domain-specific transaction characteristics can improve screening.
- Evaluate the final frozen approaches on a chronological held-out test partition.

The experiment does not aim to establish PaySim as a real banking dataset or FinOptiCloud as a production fraud detection system.

## 3. Dataset and Data Quality

PaySim is a synthetic financial transaction dataset.

The original dataset contains:

- 6,362,620 transactions.
- 8,213 simulated fraud cases.
- Fraud prevalence of approximately 0.12908%.
- 743 hourly time steps.
- Five transaction types: CASH_IN, CASH_OUT, DEBIT, PAYMENT, and TRANSFER.

Fraud cases occur in CASH_OUT and TRANSFER transactions in this dataset.

The dataset includes transaction amounts, origin and destination account identifiers, account balances before and after transactions, transaction types, timestamps represented by steps, and fraud labels.

The `isFraud` field is used as an evaluation label. It is not supplied to the anomaly detectors as an input.

The `isFlaggedFraud` field is excluded from the initial modelling features because it represents an existing detection flag and could introduce leakage.

Raw account identifiers are excluded from the baseline numerical feature experiments.

## 4. Chronological Experimental Design

The dataset was partitioned chronologically rather than randomly shuffled.

| Partition | Steps | Transactions | Fraud cases | Fraud prevalence |
|---|---|---:|---:|---:|
| Training | 1–323 | 4,463,587 | 3,643 | 0.081616% |
| Validation | 324–378 | 980,416 | 564 | 0.057527% |
| Held-out test | 379–743 | 918,617 | 4,006 | 0.436090% |

The test partition has a substantially higher fraud prevalence than the validation partition.

This prevalence shift is important because precision and PR-AUC are sensitive to class prevalence. Consequently, results across these partitions should not be interpreted as though they were measured under identical class distributions.

Training data was used to fit statistical thresholds and contextual benchmarks. Validation data was used for experiment assessment and rule selection. The held-out test partition was reserved for final evaluation after decisions were frozen.

## 5. Temporal and Feature Analysis

### 5.1 Temporal patterns

The initial temporal analysis identified unusual concentrations of fraud in certain low-volume time steps.

Some steps contained only a small number of transactions, with all transactions labelled fraudulent.

This revealed strong temporal structure in the synthetic dataset and raised the possibility that models could exploit time-step patterns rather than learn general transaction behaviour.

### 5.2 Feature compatibility

The original FinOptiCloud detector uses cloud-oriented information, including:

- Total cost.
- Usage quantity.
- CPU utilization.
- Memory utilization.
- Network usage.
- Cost per hour.
- Cost per usage unit.

PaySim does not provide direct equivalents for CPU utilization, memory utilization, cloud service cost, or SLA evidence.

The cross-domain statistical experiment therefore used:

- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

Transaction type and training-derived transaction-type amount benchmarks were used for an adapted contextual experiment.

These substitutions are approximate. Transaction type is not equivalent to cloud service category, and transaction amount relative to a type median is not equivalent to cost relative to resource utilization.

### 5.3 Post-transaction feature analysis

The retrospective experiments examined `newbalanceOrig` and `newbalanceDest`.

Adding these fields substantially improved retrospective validation metrics. However, these are post-transaction fields and are unavailable for a detector that must make a decision before transaction completion.

Their improved performance therefore does not establish equivalent real-time detection capability.

## 6. Supervised PaySim Baselines

Two supervised baselines were evaluated using the chronological training and validation partitions.

The initial pre-transaction feature set included:

- `step`
- `type`
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`

### 6.1 Validation results

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic SGD | 0.055378 | 0.980918 | 0.5080% | 98.40% | 0.010108 |
| Random Forest | 0.526115 | 0.993128 | 77.78% | 44.68% | 0.567568 |

The Logistic SGD model achieved high recall at the evaluated threshold but generated a very large number of false positives.

The Random Forest provided a substantially better precision-recall balance.

### 6.2 Temporal feature ablation

Removing `step` improved validation PR-AUC from approximately 0.531771 to 0.671344 in the corresponding feature-ablation experiment.

However, at the evaluated 0.5 threshold, precision decreased and false positives increased.

This demonstrates that ranking performance and threshold-level operational performance are different evaluation dimensions. The temporal feature also requires caution because of the unusual synthetic time-step patterns.

## 7. Retrospective Feature Experiments

The retrospective comparison examined post-transaction balance fields.

The retrospective Random Forest achieved approximately:

- PR-AUC: 0.818029
- ROC-AUC: 0.998900
- Precision: 96.16%
- Recall: 71.10%
- F1: 0.817533

Feature ablation indicated that `newbalanceDest` contributed substantial additional separation.

These results are informative for retrospective analysis, but they must not be presented as performance of a pre-transaction detector.

Post-transaction fields can encode information about transaction outcomes and are not available at the same decision point as pre-transaction inputs.

## 8. Cross-Domain Anomaly Screening

The original FinOptiCloud statistical screening methodology was evaluated using training-derived IQR bounds and Z-score thresholds.

The original statistical configuration used:

- IQR multiplier: 1.5
- Absolute Z-score threshold: 3.0

The adapted contextual method used transaction-type amount benchmarks because the cloud utilization features were unavailable.

This was an adaptation, not a faithful reproduction of the original contextual detector.

### 8.1 Held-out test results

| Detector | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Statistical anomaly detector | 270,354 | 0.9488% | 64.0290% | 0.018698 |
| Adapted contextual detector | 374,438 | 0.6124% | 57.2391% | 0.012118 |
| Combined anomaly detector | 517,971 | 0.5201% | 67.2491% | 0.010322 |

The statistical detector identified 2,565 of the 4,006 fraud cases but also generated 267,789 false positives.

The combined detector identified 2,694 fraud cases but generated 515,277 false positives.

The combined detector increased recall but produced an even larger alert burden and lower precision.

### 8.2 Interpretation

The results indicate partial signal transfer: statistical outlier-screening rules identified a meaningful proportion of simulated fraud cases.

However, the high alert rates and low precision show that the transferred rules were not operationally effective for this dataset.

The adapted contextual method also suffered from feature incompatibility. Relative transaction size did not preserve the original meaning of cloud cost relative to utilization.

## 9. False-Positive Diagnosis and Domain-Specific Calibration

False-positive analysis showed that the transferred rules generated large numbers of alerts across transaction types, including CASH_IN, PAYMENT, and DEBIT.

The amount-to-type-median ratio was insufficiently discriminative, particularly for TRANSFER transactions.

Further training-data analysis identified a strong relationship between transaction amount and origin-account balance for simulated fraud cases.

For fraudulent transactions in the training partition:

- Approximately 98.635% of CASH_OUT fraud cases had transaction amount approximately equal to `oldbalanceOrg`.
- Approximately 97.351% of TRANSFER fraud cases had transaction amount approximately equal to `oldbalanceOrg`.

This motivated a separate PaySim-specific rule.

### 9.1 Frozen origin-balance rule

The rule was defined as:

Alert when:

- `amount` is within ₹0.01 of `oldbalanceOrg`.
- `oldbalanceOrg` is greater than zero.

The rule uses a pre-transaction balance field. It does not require `newbalanceOrig` or `newbalanceDest`.

### 9.2 Validation results

| Metric | Result |
|---|---:|
| Transactions | 980,416 |
| Fraud cases | 564 |
| Alerts | 559 |
| True positives | 559 |
| False positives | 0 |
| False negatives | 5 |
| Precision | 100% |
| Recall | 99.1135% |
| F1 | 0.995548 |

The rule was selected using validation results and then evaluated on the held-out test partition without test-label-based tuning.

### 9.3 Held-out test results

| Metric | Result |
|---|---:|
| Transactions | 918,617 |
| Fraud cases | 4,006 |
| Fraud prevalence | 0.436090% |
| Alerts | 3,892 |
| True positives | 3,892 |
| False positives | 0 |
| True negatives | 914,611 |
| False negatives | 114 |
| Precision | 100% |
| Recall | 97.1543% |
| F1 | 0.985566 |
| False-positive rate | 0% |

These are empirical results on this finite synthetic test partition. They do not guarantee zero false positives on future or real-world financial transactions.

## 10. Held-Out Test Comparison

The principal test results are summarized below.

| Approach | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Transferred statistical detector | 270,354 | 0.9488% | 64.0290% | 0.018698 |
| Adapted contextual detector | 374,438 | 0.6124% | 57.2391% | 0.012118 |
| Combined anomaly detector | 517,971 | 0.5201% | 67.2491% | 0.010322 |
| PaySim Random Forest, threshold 0.6 | 1,892 | 97.7801% | 46.1807% | 0.627331 |
| PaySim origin-balance rule | 3,892 | 100% | 97.1543% | 0.985566 |

The Random Forest is a separately trained supervised classifier. It is not a transferred FinOptiCloud detector.

The origin-balance rule is a separate domain-specific heuristic. It is not part of the original FinOptiCloud algorithm.

## 11. Key Findings

### Finding 1: Statistical methodology transfers some signal

The original statistical screening approach identified 64.03% of test fraud cases.

However, its precision was below 1%, and it flagged approximately 29.43% of all test transactions.

This is evidence of partial signal transfer, not successful operational transfer.

### Finding 2: Contextual feature compatibility matters

The original contextual methodology depends on cloud utilization and relative service cost.

PaySim does not contain equivalent information. The transaction-type adaptation could not preserve the original contextual meaning and generated excessive alerts.

### Finding 3: Supervised models provide a separate benchmark

The PaySim-trained Random Forest achieved substantially better precision than the transferred anomaly rules.

This demonstrates the value of domain-specific supervised modelling for this dataset, but does not prove that the original FinOptiCloud detector transfers successfully.

### Finding 4: Dataset-specific patterns can dominate results

The origin-balance equality rule achieved very strong performance on the synthetic PaySim test partition.

This relationship may reflect PaySim's fraud-generation mechanism. Independent validation is required before drawing conclusions about real financial transactions.

### Finding 5: Data availability defines the decision point

Post-transaction balance features improved retrospective model performance but cannot be assumed available for pre-transaction decisions.

Evaluation must distinguish retrospective analysis from real-time detection.

## 12. Limitations

1. PaySim is synthetic and does not represent the full complexity of real banking transactions.
2. The `isFraud` label represents simulated fraud, not a universal anomaly label.
3. The test partition has a substantially different fraud prevalence from validation.
4. Cloud utilization and service-cost features have no direct PaySim equivalents.
5. The adapted contextual detector is not an exact reproduction of the original cloud contextual logic.
6. Amounts and balances are highly skewed, which affects the behaviour of statistical outlier thresholds.
7. Temporal patterns in PaySim may allow models to exploit synthetic data-generation structure.
8. Retrospective features are not suitable as pre-transaction inputs.
9. The origin-balance rule requires independent validation on other datasets.
10. A finite test set with zero false positives does not establish a universal zero false-positive rate.

## 13. Final Conclusion

The experiment demonstrates that FinOptiCloud's statistical anomaly-screening principles can identify some suspicious observations in a different domain. However, applying cloud-oriented rules to synthetic financial transactions without equivalent domain context results in excessive false positives.

The original statistical detector achieved 64.03% recall on the held-out PaySim test partition, but its precision was only 0.9488%.

The adapted contextual and combined approaches also generated substantial alert volumes.

A separate PaySim-specific origin-balance equality rule achieved 100% precision and 97.1543% recall on the held-out test partition. This is a strong dataset-specific result, but it does not establish real-world generalization or direct transfer of FinOptiCloud.

The central conclusion is:

**Cross-domain anomaly detection requires more than transferring numerical thresholds. It requires compatible features, meaningful contextual information, careful treatment of data availability, leakage prevention, and independent evaluation in the target domain.**

PaySim should therefore be presented as a synthetic cross-domain stress test of FinOptiCloud's anomaly-screening methodology, accompanied by separate supervised and domain-specific experiments—not as proof that FinOptiCloud is a production-ready financial fraud detector.
