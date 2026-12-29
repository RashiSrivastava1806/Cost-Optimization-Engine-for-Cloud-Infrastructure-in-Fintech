# Origin-Balance Equality Rule — Held-Out Test Evaluation

## Frozen rule

Alert when amount is within ₹0.01 of oldbalanceOrg and oldbalanceOrg is greater than zero.

The rule was selected using validation results and was not recalibrated using test labels.

## Overall test metrics

 transactions  fraud_cases  fraud_prevalence_pct  alerts  true_positives  false_positives  true_negatives  false_negatives  precision_pct  recall_pct       f1  false_positive_rate_pct  alert_rate_pct
       918617         4006               0.43609    3892            3892                0          914611              114          100.0   97.154269 0.985566                      0.0         0.42368

## Results by transaction type

    type  transactions  fraud_cases  alerts  true_positives  false_positives
 CASH_IN        204069            0       0               0                0
CASH_OUT        310302         2003    1990            1990                0
   DEBIT          6588            0       0               0                0
 PAYMENT        317437            0       0               0                0
TRANSFER         80221         2003    1902            1902                0
