# PaySim Temporal Robustness and Feature Leakage Assessment

## 1. Objective

This experiment investigates the temporal robustness and feature availability of supervised fraud detection models trained on the synthetic PaySim transaction dataset.

The analysis focuses on:

1. Examining temporal differences between training and validation periods.
2. Measuring the effect of including the transaction step as a predictive feature.
3. Comparing pre-transaction and retrospective fraud detection models.
4. Measuring the individual contributions of post-transaction balance features.
5. Identifying temporal information leakage and deployment limitations.

The purpose is to understand how feature availability and synthetic temporal patterns influence fraud detection performance.

This experiment evaluates a newly trained PaySim fraud classifier. It does not, by itself, demonstrate direct transfer of FinOptiCloud's original cloud anomaly detection model.

---

## 2. Dataset and Experimental Setup

The dataset contains 6,362,620 synthetic financial transactions and 8,213 labelled fraudulent transactions.

The chronological partitions are:

| Partition | Steps | Transactions | Fraud cases | Fraud prevalence |
|---|---:|---:|---:|---:|
| Training | 1–323 | 4,463,587 | 3,643 | 0.081616% |
| Validation | 324–378 | 980,416 | 564 | 0.057527% |
| Test | 379–743 | 918,617 | 4,006 | 0.436090% |

Training and validation data were used for the experiments documented here. The held-out test partition was not used.

Random Forest experiments used a common training sample of 500,000 transactions, containing 408 fraudulent transactions.

The Random Forest configuration was:

- Number of estimators: 150
- Maximum depth: 16
- Minimum samples per leaf: 5
- Class weight: balanced_subsample
- Random state: 42
- Parallel execution: enabled

Performance was evaluated using PR-AUC, precision, recall, F1-score, false positives, and false negatives.

PR-AUC is particularly relevant because fraud represents a very small proportion of the dataset.

---

## 3. Temporal Distribution Analysis

The PaySim dataset contains 743 hourly steps grouped into 31 simulated days.

The chronological training and validation partitions have different fraud prevalence:

- Training prevalence: 0.081616%
- Validation prevalence: 0.057527%

The temporal analysis also identified intervals with unusually high fraud concentration.

A number of steps contained 100% fraudulent transactions despite having very low transaction volumes. Examples include:

- Training step 28: 4 transactions, all fraudulent.
- Training step 31: 12 transactions, all fraudulent.
- Training step 58: 20 transactions, all fraudulent.
- Validation step 343: 12 transactions, all fraudulent.

These intervals indicate strong temporal structure in the synthetic dataset.

However, a 100% fraud rate based on a very small number of transactions should not be interpreted as a reliable real-world fraud pattern.

The observations suggest that the synthetic data generation process may introduce temporal shortcuts that a machine learning model can exploit.

Consequently, temporal features require additional robustness testing before being considered reliable predictors.

---

## 4. Feature Ablation: Effect of the Step Feature

Two Random Forest configurations were compared:

1. A model using the step feature.
2. A model excluding the step feature.

Both models used the same training sample and validation data.

| Metric | With step | Without step |
|---|---:|---:|
| PR-AUC | 0.531771 | 0.671344 |
| ROC-AUC | 0.993950 | 0.996750 |
| Precision | 0.765060 | 0.337662 |
| Recall | 0.450355 | 0.737589 |
| F1-score | 0.566964 | 0.463252 |
| False positives | 78 | 816 |
| False negatives | 310 | 148 |

### Interpretation

Removing the step feature improved PR-AUC and recall.

However, precision decreased considerably and false positives increased.

This indicates that the step feature influences the model's classification behaviour.

The result does not establish that the step feature is inherently harmful. Instead, it demonstrates a trade-off between ranking performance, fraud coverage, and alert volume.

The temporal structure of PaySim makes it important to avoid relying exclusively on step-dependent patterns.

Further evaluation under different temporal periods is necessary before drawing conclusions about temporal generalization.

---

## 5. Pre-Transaction Versus Retrospective Model Comparison

Two feature configurations were compared.

### 5.1 Pre-transaction model

The pre-transaction model used:

- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

These features represent information available before transaction completion, assuming the account balance information is available at the prediction point.

Validation results:

| Metric | Result |
|---|---:|
| PR-AUC | 0.534266 |
| ROC-AUC | 0.994850 |
| Precision | 0.762763 |
| Recall | 0.450355 |
| F1-score | 0.566332 |
| False positives | 79 |
| False negatives | 310 |

### 5.2 Retrospective model

The retrospective model additionally used:

- newbalanceOrig
- newbalanceDest

These features describe account balances after transaction execution.

Validation results:

| Metric | Result |
|---|---:|
| PR-AUC | 0.818029 |
| ROC-AUC | 0.998900 |
| Precision | 0.961631 |
| Recall | 0.710993 |
| F1-score | 0.817533 |
| False positives | 16 |
| False negatives | 163 |

### Interpretation

The retrospective model achieved substantially stronger validation performance.

However, the improvement comes partly from information that is unavailable before transaction completion.

Therefore, the retrospective model is suitable for studying post-transaction investigation and audit scenarios, not as evidence of equivalent real-time detection capability.

The higher retrospective scores should not be presented as proof of superior pre-transaction fraud detection.

---

## 6. Individual Post-Transaction Feature Ablation

To understand the contribution of each post-transaction balance, four configurations were evaluated using the same training sample and validation set.

| Configuration | PR-AUC | Precision | Recall | F1-score | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Pre-transaction baseline | 0.534266 | 0.762763 | 0.450355 | 0.566332 | 79 | 310 |
| Add newbalanceOrig | 0.713798 | 0.816940 | 0.530142 | 0.643011 | 67 | 265 |
| Add newbalanceDest | 0.751142 | 0.972431 | 0.687943 | 0.805815 | 11 | 176 |
| Add both post-transaction balances | 0.815156 | 0.961353 | 0.705674 | 0.813906 | 16 | 166 |

### 6.1 Origin balance contribution

Adding newbalanceOrig improved PR-AUC from 0.534266 to 0.713798.

Recall increased from approximately 45.04% to 53.01%.

This indicates that the post-transaction origin balance provides additional information for distinguishing fraudulent transactions.

### 6.2 Destination balance contribution

Adding newbalanceDest improved PR-AUC to 0.751142.

Precision increased to approximately 97.24%, while recall increased to approximately 68.79%.

False positives decreased from 79 to 11.

This feature produced a particularly substantial improvement over the pre-transaction baseline.

### 6.3 Combined balance contribution

Adding both post-transaction balances produced the highest PR-AUC and F1-score among the four configurations.

The combined model achieved:

- PR-AUC: 0.815156
- Precision: 96.14%
- Recall: 70.57%
- F1-score: 0.813906

However, destination balance alone achieved slightly higher precision.

The results suggest that both post-transaction balance features provide useful retrospective information, with destination balance contributing particularly strongly.

---

## 7. Feature Importance Analysis

The feature importance results provide additional insight into the models.

### 7.1 Pre-transaction baseline

The most important features were:

| Feature | Importance |
|---|---:|
| oldbalanceOrg | 0.297917 |
| amount | 0.238699 |
| type_TRANSFER | 0.093827 |
| oldbalanceDest | 0.089707 |
| type_CASH_IN | 0.086050 |

### 7.2 Model with newbalanceOrig

The most important features were:

| Feature | Importance |
|---|---:|
| oldbalanceOrg | 0.314348 |
| amount | 0.186517 |
| newbalanceOrig | 0.158826 |
| type_PAYMENT | 0.077357 |

### 7.3 Model with newbalanceDest

The most important features were:

| Feature | Importance |
|---|---:|
| oldbalanceOrg | 0.273716 |
| amount | 0.194451 |
| type_TRANSFER | 0.104153 |
| type_CASH_IN | 0.085393 |
| type_PAYMENT | 0.082244 |
| newbalanceDest | 0.081243 |

### 7.4 Model with both balances

The most important features were:

| Feature | Importance |
|---|---:|
| oldbalanceOrg | 0.307480 |
| newbalanceOrig | 0.165645 |
| amount | 0.143366 |
| type_TRANSFER | 0.080147 |
| type_PAYMENT | 0.074999 |
| newbalanceDest | 0.068642 |

Feature importance reflects the contribution of features to the trained Random Forest's predictive decisions. It does not establish causation or independent predictive effects.

---

## 8. Temporal Information Leakage and Feature Availability

The experiments identify two important risks.

### 8.1 Post-transaction feature leakage

The newbalanceOrig and newbalanceDest features are calculated after transaction execution.

Using them in a model intended to generate pre-transaction alerts would introduce temporal information leakage.

This is distinct from directly including the target variable isFraud as a predictor.

The retrospective model should therefore be treated as a separate post-transaction analysis experiment.

### 8.2 Temporal shortcut risk

The step feature may capture patterns specific to the synthetic data generation process.

Its removal improves PR-AUC and recall in the feature ablation experiment, but also increases false positives at the selected threshold.

A reliable deployment decision requires evaluation on later unseen periods and under changing fraud prevalence.

---

## 9. Experimental Limitations

The following limitations apply:

1. PaySim is a synthetic financial transaction dataset, not real banking transaction data.
2. The dataset may contain artificial temporal and balance-related patterns.
3. The Random Forest experiments used a 500,000-row training sample rather than the complete training partition.
4. The validation results are based on one chronological validation period.
5. Fraud prevalence differs considerably between training, validation, and test partitions.
6. The threshold of 0.5 is a fixed comparison threshold, not necessarily the optimal operational threshold.
7. Feature importance does not establish causality.
8. Retrospective features cannot support a pre-transaction prediction claim.
9. These supervised experiments do not directly evaluate the original FinOptiCloud anomaly detection model.

The held-out test partition remains reserved for final evaluation after feature selection and evaluation decisions have been finalized.

---

## 10. Conclusions

The experiments demonstrate that feature availability and temporal structure substantially influence fraud detection performance on PaySim.

The pre-transaction model provides the relevant baseline for real-time fraud detection.

The retrospective model achieves stronger validation metrics because it has access to post-transaction account balances.

The individual feature ablation experiment shows that newbalanceDest contributes particularly strong retrospective predictive information, while the combination of both post-transaction balances produces the highest PR-AUC and F1-score.

Removing the step feature improves PR-AUC and recall but increases false positives, highlighting the importance of balancing detection coverage with operational alert volume.

These findings establish the need to distinguish between real-time detection and retrospective investigation.

Finally, the PaySim supervised fraud experiments constitute a cross-domain evaluation of a newly trained classifier. They do not establish direct transferability of FinOptiCloud's original cloud anomaly detection model. That requires a separate experiment applying the original anomaly detection methodology to the new domain without conflating retraining with transfer.


---

## 11. Final Held-Out Test Evaluation

After completing feature selection and freezing the evaluation threshold, the previously trained Random Forest was evaluated on the chronological test partition (steps 379–743).

The model was not retrained, and the test partition was not used for threshold selection.

### 11.1 Evaluation configuration

- Model: Random Forest
- Features: step, type, amount, oldbalanceOrg, oldbalanceDest
- Threshold: 0.60
- Training sample: 500,000 transactions
- Test transactions: 918,617
- Test fraud cases: 4,006
- Test fraud prevalence: 0.436090%

### 11.2 Final test metrics

| Metric | Test result |
|---|---:|
| PR-AUC | 0.702863 |
| ROC-AUC | 0.993108 |
| Precision | 0.977801 |
| Recall | 0.461807 |
| F1-score | 0.627331 |
| True positives | 1,850 |
| False positives | 42 |
| True negatives | 914,569 |
| False negatives | 2,156 |
| Prediction time | 2.85 seconds |

### 11.3 Confusion matrix

| Actual / Predicted | Fraud | Non-fraud |
|---|---:|---:|
| Fraud | 1,850 | 2,156 |
| Non-fraud | 42 | 914,569 |

### 11.4 Validation versus test comparison

| Metric | Validation | Test |
|---|---:|---:|
| PR-AUC | 0.526116 | 0.702863 |
| ROC-AUC | 0.993128 | 0.993108 |
| Precision | 0.882784 | 0.977801 |
| Recall | 0.427305 | 0.461807 |
| F1-score | 0.575866 | 0.627331 |

The test partition has a fraud prevalence of 0.436090%, compared with 0.057527% in validation.

This represents a substantial change in class prevalence. Precision and PR-AUC are sensitive to class prevalence, so their increase should not be interpreted as proof that the model became intrinsically better at generalization.

The ROC-AUC remained nearly unchanged, indicating similar overall ranking discrimination under the two evaluation periods.

At the frozen threshold, the model identified 1,850 fraudulent transactions while generating 42 false-positive alerts. However, it missed 2,156 fraudulent transactions.

Consequently, the model demonstrates a high-precision, relatively low-recall operating point. It should not be described as a high-coverage fraud detection system.

### 11.5 Final interpretation

The held-out chronological evaluation provides evidence that the pre-transaction Random Forest maintains strong ranking performance on the later PaySim period.

However, the model's recall of approximately 46.18% indicates that more than half of the fraudulent transactions were not detected at the selected threshold.

The results must be interpreted within the limitations of the synthetic dataset and its temporal and prevalence characteristics.

This evaluation concerns the newly trained PaySim supervised fraud classifier. It does not establish direct transferability of FinOptiCloud's original cloud anomaly detection component.

