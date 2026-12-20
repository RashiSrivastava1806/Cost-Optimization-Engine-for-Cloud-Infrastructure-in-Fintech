# PaySim Fraud Detection Evaluation

## 1. Objective

Evaluate baseline fraud classifiers using chronological validation data.
Investigate ranking quality, classification thresholds and limited
investigation capacity.

The test partition remains untouched.

## 2. Validation dataset

- Transactions: 980,416
- Fraud cases: 564
- Fraud prevalence: 0.057527%

## 3. Ranking performance

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic SGD | 0.055378 | 0.980918 |
| Random Forest | 0.526115 | 0.993128 |

Random Forest demonstrates substantially better ranking performance.

The validation fraud prevalence provides a PR-AUC reference baseline
of approximately 0.000575 for an uninformative random ranking.

## 4. Threshold analysis

Selected Random Forest results:

| Threshold | Alerts | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0.30 | 3,177 | 0.11709 | 0.65957 | 0.19888 |
| 0.40 | 425 | 0.65882 | 0.49645 | 0.56623 |
| 0.50 | 324 | 0.77778 | 0.44681 | 0.56757 |
| 0.60 | 273 | 0.88278 | 0.42730 | 0.57587 |
| 0.70 | 145 | 0.97931 | 0.25177 | 0.40056 |

Increasing the threshold reduces alert volume and increases precision,
but generally reduces recall.

The highest F1 among these selected operating points is obtained at
threshold 0.60. Threshold selection must nevertheless account for
business costs and operational capacity.

## 5. Logistic classifier observations

At threshold 0.50:

- True positives: 555
- False positives: 108,696
- False negatives: 9
- Precision: 0.508%
- Recall: 98.404%

The model achieves high recall but produces an excessive number of
false alerts.

## 6. Random Forest alert-budget analysis

| Alert budget | Fraud detected | Precision@K | Recall@K |
|---:|---:|---:|---:|
| 100 | 100 | 100.00% | 17.73% |
| 250 | 225 | 90.00% | 39.89% |
| 500 | 285 | 57.00% | 50.53% |
| 1,000 | 307 | 30.70% | 54.43% |
| 2,500 | 342 | 13.68% | 60.64% |
| 5,000 | 423 | 8.46% | 75.00% |
| 10,000 | 481 | 4.81% | 85.28% |
| 25,000 | 515 | 2.06% | 91.31% |
| 50,000 | 553 | 1.106% | 98.05% |

The Random Forest ranks many fraud cases near the top of its prediction
list. This makes alert-budget evaluation particularly informative.

The top-100 result is an observation on this validation sample only.
It must not be interpreted as a guarantee of perfect future precision.

## 7. Preliminary conclusions

1. Random Forest substantially outperforms Logistic SGD on PR-AUC.
2. Random Forest provides a better precision-recall trade-off.
3. Threshold 0.60 is a promising validation operating point when
   precision is prioritized.
4. Threshold 0.30 is a possible higher-recall operating point but
   generates substantially more alerts.
5. Alert-budget evaluation demonstrates the value of ranking-based
   investigation prioritization.
6. No threshold has been evaluated on the held-out test partition.

## 8. Limitations

- Validation represents one chronological period.
- Threshold performance may change under temporal distribution shift.
- Alert-budget results depend on the validation fraud prevalence.
- The Random Forest was trained on a 500,000-row sample.
- PaySim is a synthetic dataset and cannot establish real-world
  fraud detection effectiveness.
- Model scores are not necessarily calibrated probabilities.

## 9. Generated artifacts

- evaluate_baselines.py
- 07_threshold_analysis.csv
- 07_alert_budget_analysis.csv
- 07_ranking_metrics.csv

## 10. Next steps

Evaluate temporal robustness, feature ablation and the distinction
between pre-transaction and retrospective detection.
Keep the test set untouched until the final evaluation protocol
and threshold selection are frozen.
