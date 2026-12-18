# PaySim Feature Behaviour and Leakage Assessment

## 1. Numerical feature analysis

The following statistics compare numerical features between fraud
and non-fraud transactions.

| Feature | Label | Count | Mean | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| amount | 0 | 6,354,407 | 178,197.04 | 0.01 | 92,445,516.64 |
| oldbalanceOrg | 0 | 6,354,407 | 832,828.71 | 0.00 | 43,818,855.30 |
| oldbalanceDest | 0 | 6,354,407 | 1,101,420.87 | 0.00 | 356,015,889.35 |
| newbalanceOrig | 0 | 6,354,407 | 855,970.23 | 0.00 | 43,686,616.33 |
| newbalanceDest | 0 | 6,354,407 | 1,224,925.68 | 0.00 | 356,179,278.92 |
| amount | 1 | 8,213 | 1,467,967.30 | 0.00 | 10,000,000.00 |
| oldbalanceOrg | 1 | 8,213 | 1,649,667.61 | 0.00 | 59,585,040.37 |
| oldbalanceDest | 1 | 8,213 | 544,249.62 | 0.00 | 236,230,516.82 |
| newbalanceOrig | 1 | 8,213 | 192,392.63 | 0.00 | 49,585,040.37 |
| newbalanceDest | 1 | 8,213 | 1,279,707.62 | 0.00 | 236,726,494.66 |

## 2. Transaction type and fraud association

| Type | Transactions | Fraud cases | Fraud rate |
|---|---:|---:|---:|
| CASH_IN | 1,399,284 | 0 | 0.00000% |
| CASH_OUT | 2,237,500 | 4,116 | 0.18396% |
| DEBIT | 41,432 | 0 | 0.00000% |
| PAYMENT | 2,151,495 | 0 | 0.00000% |
| TRANSFER | 532,909 | 4,097 | 0.76880% |

## 3. Balance consistency analysis

Two accounting-style checks were evaluated:

**Origin balance:**

`newbalanceOrig = oldbalanceOrg - amount`

**Destination balance:**

`newbalanceDest = oldbalanceDest + amount`

A discrepancy is recorded when the absolute difference exceeds 0.01.

The amount-exceeds-origin indicator checks whether the transaction
amount is greater than the sender's old balance.

| Type | Label | Transactions | Origin mismatch | Destination mismatch | Amount exceeds origin |
|---|---:|---:|---:|---:|---:|
| CASH_IN | 0 | 1,399,284 | 100.000% | 100.000% | 34.127% |
| CASH_OUT | 0 | 2,233,384 | 89.158% | 22.696% | 88.704% |
| CASH_OUT | 1 | 4,116 | 0.583% | 13.241% | 0.583% |
| DEBIT | 0 | 41,432 | 30.078% | 23.245% | 28.447% |
| PAYMENT | 0 | 2,151,495 | 54.190% | 100.000% | 51.179% |
| TRANSFER | 0 | 528,812 | 96.208% | 22.071% | 95.971% |
| TRANSFER | 1 | 4,097 | 0.513% | 99.951% | 0.122% |

## 4. Interpretation

Balance discrepancies differ substantially across transaction types.
The accounting equations should not be assumed to apply uniformly
to all transaction categories. Merchant-like destinations and
different transaction operations may follow different balance rules.

The observed differences between fraud and non-fraud groups are
associations in this synthetic dataset. They do not establish that
a discrepancy causes fraud.

## 5. Feature availability and leakage policy

| Feature | Availability | Initial model policy |
|---|---|---|
| step | Transaction simulation time | Include cautiously; test without it too |
| type | Transaction type | Include as categorical |
| amount | Transaction amount | Include |
| nameOrig | Origin account identifier | Exclude from baseline |
| oldbalanceOrg | Pre-transaction origin balance | Include cautiously |
| nameDest | Destination account identifier | Exclude from baseline |
| oldbalanceDest | Pre-transaction destination balance | Include cautiously |
| newbalanceOrig | Post-transaction origin balance | Exclude from pre-transaction model |
| newbalanceDest | Post-transaction destination balance | Exclude from pre-transaction model |
| isFraud | Target label | Target only; never an input |
| isFlaggedFraud | Existing detection flag | Exclude from initial model |

### Pre-transaction feature set

- step
- type
- amount
- oldbalanceOrg
- oldbalanceDest

### Retrospective feature set

The retrospective experiment may additionally use newbalanceOrig,
newbalanceDest and derived balance discrepancy indicators.
Its results must not be presented as real-time pre-transaction
detection performance.

## 6. Important modelling risks

1. Transaction type is strongly associated with the fraud label.
2. Post-transaction balances are unavailable before transaction completion.
3. Account identifiers can create memorization and entity leakage risks.
4. Existing fraud flags can leak prior detection decisions.
5. Synthetic balance rules may not represent real banking systems.

## 7. Conclusion

The initial modelling experiment will use a restricted pre-transaction
feature set. A separate retrospective experiment can assess the
additional predictive value of post-transaction information.
These experiments will be evaluated separately.
