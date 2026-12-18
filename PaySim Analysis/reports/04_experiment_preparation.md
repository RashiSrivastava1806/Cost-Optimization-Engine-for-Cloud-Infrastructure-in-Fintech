# PaySim Chronological Experiment Preparation

## 1. Objective

This analysis evaluates possible chronological train, validation
and test partitions before model development. No random shuffling
is performed.

## 2. Why chronological evaluation is necessary

Previous analysis found substantial temporal variation in transaction
volume and fraud prevalence. Random splitting could distribute
transactions from similar time periods across all partitions and
conceal temporal generalization problems.

## 3. Candidate split comparison

The following alternatives are evaluated:

- 50/25/25 by simulation time
- 60/20/20 by simulation time
- 70/15/15 by simulation time
- 70/15/15 by cumulative transaction volume

All candidates preserve chronological order.

| Candidate | Partition | Steps | Transactions | Fraud | Non-fraud | Fraud rate | Transaction share |
|---|---|---:|---:|---:|---:|---:|---:|
| 50_25_25_time | train | 1-372 | 5,285,888 | 4,153 | 5,281,735 | 0.07857% | 83.08% |
| 50_25_25_time | validation | 373-558 | 882,807 | 2,012 | 880,795 | 0.22791% | 13.87% |
| 50_25_25_time | test | 559-743 | 193,925 | 2,048 | 191,877 | 1.05608% | 3.05% |
| 60_20_20_time | train | 1-446 | 6,010,949 | 5,019 | 6,005,930 | 0.08350% | 94.47% |
| 60_20_20_time | validation | 447-594 | 228,091 | 1,540 | 226,551 | 0.67517% | 3.58% |
| 60_20_20_time | test | 595-743 | 123,580 | 1,654 | 121,926 | 1.33840% | 1.94% |
| 70_15_15_time | train | 1-520 | 6,082,007 | 5,781 | 6,076,226 | 0.09505% | 95.59% |
| 70_15_15_time | validation | 521-631 | 191,147 | 1,180 | 189,967 | 0.61733% | 3.00% |
| 70_15_15_time | test | 632-743 | 89,466 | 1,252 | 88,214 | 1.39941% | 1.41% |
| quarter_based | train | 1-372 | 5,285,888 | 4,153 | 5,281,735 | 0.07857% | 83.08% |
| quarter_based | validation | 373-558 | 882,807 | 2,012 | 880,795 | 0.22791% | 13.87% |
| quarter_based | test | 559-743 | 193,925 | 2,048 | 191,877 | 1.05608% | 3.05% |
| 70_15_15_volume | train | 1-323 | 4,463,587 | 3,643 | 4,459,944 | 0.08162% | 70.15% |
| 70_15_15_volume | validation | 324-378 | 980,416 | 564 | 979,852 | 0.05753% | 15.41% |
| 70_15_15_volume | test | 379-743 | 918,617 | 4,006 | 914,611 | 0.43609% | 14.44% |

## 4. Split selection criteria

A final split must be assessed using:

1. Sufficient fraud examples in training, validation and test.
2. Sufficient total observations in each partition.
3. Strict chronological separation.
4. Fraud prevalence differences between periods.
5. The effect of temporal drift on model evaluation.
6. Whether the final test set represents a meaningful future period.

A split with a very small test partition may produce unstable
performance estimates. A split with a radically different fraud
prevalence may be a valuable stress test but must be interpreted
as an out-of-time evaluation under distribution shift.

No candidate should be selected solely because its class distribution
is convenient or because it produces better model performance.

## 5. Initial pre-transaction feature set

- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

## 6. Retrospective feature set

The retrospective experiment may additionally include:

- newbalanceOrig
- newbalanceDest
- Derived origin balance discrepancy
- Derived destination balance discrepancy

This feature set represents post-transaction analysis and must be
evaluated separately from pre-transaction detection.

## 7. Excluded fields

- isFraud: target label only.
- isFlaggedFraud: existing detection flag.
- nameOrig and nameDest: raw identifiers excluded from the baseline.

Account identifiers may be investigated separately for graph-based
or behavioural modelling, with explicit entity leakage controls.

## 8. Evaluation protocol

- Fit preprocessing transformations on training data only.
- Apply the fitted transformations to validation and test data.
- Select model parameters and classification thresholds using
  training and validation data only.
- Do not use the test set for feature selection or threshold tuning.
- Report PR-AUC, precision, recall, F1 and confusion matrix.
- Report ROC-AUC as a secondary metric.
- Evaluate performance at practical alert budgets.
- Compare performance with and without the simulation step feature.

## 9. Reproducibility

Run from the repository root:

```bash
python "PaySim Analysis/prepare_experiment.py"
```

The script generates candidate split summaries without duplicating
the large source dataset.
