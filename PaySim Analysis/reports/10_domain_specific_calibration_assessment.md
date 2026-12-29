# Commit 10 — Domain-Specific Calibration and False-Positive Assessment

## 1. Objective

Investigate why the cross-domain anomaly-detection methods generated excessive
false positives on PaySim and evaluate whether domain-specific calibration
could improve their usefulness.

The experiment also investigated origin-account balance behaviour as a
potential pre-transaction fraud signal.

PaySim is a synthetic financial transaction dataset. Its `isFraud` label
represents simulated fraud, not a general ground-truth anomaly label.

## 2. False-positive diagnosis

Validation results from the original cross-domain experiment:

| Detector | Alerts | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Statistical | 298,862 | 349 | 298,513 | 0.1168% | 61.88% |
| Adapted contextual | 443,481 | 306 | 443,175 | 0.0690% | 54.26% |
| Combined | 591,146 | 367 | 590,779 | 0.0621% | 65.07% |

False-positive analysis showed that all transaction types generated alerts,
including CASH_IN, PAYMENT and DEBIT, for which the training partition
contained no fraud cases.

The amount-to-transaction-type-median contextual rule was therefore too
broad to distinguish unusual transaction sizes from simulated fraud.

## 3. Training-based domain analysis

Training fraud distribution:

| Type | Transactions | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|
| CASH_IN | 977,376 | 0 | 0% |
| CASH_OUT | 1,582,647 | 1,831 | 0.1157% |
| DEBIT | 27,764 | 0 | 0% |
| PAYMENT | 1,506,552 | 0 | 0% |
| TRANSFER | 369,248 | 1,812 | 0.4907% |

The amount-to-type-median ratio showed separation for CASH_OUT but substantial
overlap for TRANSFER.

A more informative pattern was found in the relationship between transaction
amount and origin balance.

For fraudulent transactions:
- 98.635% of CASH_OUT fraud cases had amount approximately equal to
  oldbalanceOrg.
- 97.351% of TRANSFER fraud cases had amount approximately equal to
  oldbalanceOrg.

The displayed fraud quantiles for both types had an amount-to-origin-balance
ratio of 1.0.

This was treated as a candidate PaySim-specific signal, not as a general
financial fraud principle.

## 4. Amount-ratio calibration experiment

Twenty-five combinations of CASH_OUT and TRANSFER amount-to-type-median
thresholds were evaluated on validation data.

The best tested combination by validation F1 was:
- CASH_OUT threshold: 5.0
- TRANSFER threshold: 8.0
- Alerts: 6,259
- True positives: 132
- False positives: 6,127
- Precision: 2.109%
- Recall: 23.404%
- F1: 0.038693

Although this reduced alert volume substantially, fraud detection performance
remained weak.

## 5. Origin-balance equality rule

The candidate rule was:

Alert when:
- amount is within ₹0.01 of oldbalanceOrg; and
- oldbalanceOrg is greater than zero.

This uses oldbalanceOrg, a pre-transaction field. It does not use
newbalanceOrig or newbalanceDest, which are post-transaction fields.

### Validation results

- Transactions: 980,416
- Fraud cases: 564
- Alerts: 559
- True positives: 559
- False positives: 0
- False negatives: 5
- Precision: 100%
- Recall: 99.1135%
- F1: 0.995548

### Held-out chronological test results

The rule was frozen after validation and evaluated on test steps 379–743.

- Transactions: 918,617
- Fraud cases: 4,006
- Fraud prevalence: 0.43609%
- Alerts: 3,892
- True positives: 3,892
- False positives: 0
- True negatives: 914,611
- False negatives: 114
- Precision: 100%
- Recall: 97.1543%
- F1: 0.985566
- False-positive rate: 0%

### Test results by transaction type

| Type | Fraud cases | Alerts | True positives | False positives |
|---|---:|---:|---:|---:|
| CASH_IN | 0 | 0 | 0 | 0 |
| CASH_OUT | 2,003 | 1,990 | 1,990 | 0 |
| DEBIT | 0 | 0 | 0 | 0 |
| PAYMENT | 0 | 0 | 0 | 0 |
| TRANSFER | 2,003 | 1,902 | 1,902 | 0 |

## 6. Held-out detector comparison

All metrics below are from the chronological test partition.

| Method | Alerts | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Statistical anomaly detector | 270,354 | 0.9488% | 64.0290% | 0.018698 |
| Adapted contextual detector | 374,438 | 0.6124% | 57.2391% | 0.012118 |
| Combined anomaly detector | 517,971 | 0.5201% | 67.2491% | 0.010322 |
| Random Forest, threshold 0.6 | 1,892 | 97.7801% | 46.1807% | 0.627331 |
| Origin-balance equality rule | 3,892 | 100% | 97.1543% | 0.985566 |

The Random Forest is a separately trained supervised model. Its results
must not be described as direct transfer of the FinOptiCloud detector.

## 7. Interpretation

The original statistical anomaly methodology identified some PaySim fraud
cases, but generated an impractically large number of false positives.

The adapted contextual method also produced excessive alerts. Comparing
transaction amounts against transaction-type medians was insufficiently
discriminative.

The origin-balance equality rule performed substantially better on both
validation and held-out test partitions.

However, this result must be interpreted carefully:

1. PaySim is synthetic and may encode fraud-generation rules that make
   this relationship unusually deterministic.
2. The origin-balance equality condition may be a dataset-specific proxy
   for the simulated fraud-generation process.
3. The result does not establish equivalent performance on real banking
   transactions or other financial datasets.
4. The result does not establish direct transferability of the original
   FinOptiCloud contextual detector.
5. The absence of false positives in this finite test partition does not
   guarantee a zero false-positive rate in future or real-world data.

## 8. Relationship to FinOptiCloud

This experiment separates two findings:

- Cross-domain evaluation of the original statistical anomaly methodology
  and an adapted contextual heuristic.
- Discovery and evaluation of a new PaySim-specific origin-balance rule.

The second finding is a domain-specific adaptation. It is not evidence that
the original cloud-cost anomaly detector can be applied unchanged to
financial fraud detection.

PaySim has no direct equivalents for cloud CPU utilization, memory
utilization, service-level agreements, or cloud resource cost efficiency.
Consequently, the original cloud contextual logic cannot be reproduced
faithfully using transaction amount alone.

## 9. Conclusion

The cross-domain experiment exposed a major limitation of applying
cloud-oriented anomaly rules to a financial transaction dataset:
unusual numerical values do not necessarily indicate fraud.

Domain-specific investigation identified a strong origin-balance equality
signal in PaySim. The frozen rule achieved 100% precision and 97.1543%
recall on the held-out chronological test partition.

This is a strong result for the PaySim experiment, but it should be
reported as a synthetic-dataset-specific finding requiring independent
validation on real financial data.

The central conclusion is not that FinOptiCloud has become a fraud detector.
It is that cross-domain anomaly detection requires careful feature
compatibility analysis, domain-aware evaluation, and explicit separation
between transferable methodology and newly discovered domain-specific rules.
