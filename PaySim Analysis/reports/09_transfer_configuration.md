# PaySim Cross-Domain Detector Configuration

Thresholds and contextual benchmarks were fitted using training data only.

## Statistical thresholds

| Feature | Lower IQR | Upper IQR | Mean | Standard deviation |
|---|---:|---:|---:|---:|
| amount | -280394.877930 | 501539.676758 | 174802.265625 | 623805.875000 |
| oldbalanceOrg | -162349.500000 | 270582.500000 | 840004.500000 | 2912230.250000 |
| oldbalanceDest | -1411061.765625 | 2351769.609375 | 1036872.187500 | 2846950.500000 |

## Contextual benchmarks

Overall training median amount: 75005.953125

| Transaction type | Training median amount |
|---|---:|
| CASH_IN | 142371.953125 |
| CASH_OUT | 147771.687500 |
| DEBIT | 3117.775024 |
| PAYMENT | 9008.535156 |
| TRANSFER | 466151.546875 |

## Fixed configuration

- IQR multiplier: 1.5
- Z-score threshold: 3.0
- Contextual ratio threshold: 1.25
- Statistical rule: any compatible feature crosses IQR or Z-score threshold.
- Adapted contextual rule: amount is at least 1.25 times its transaction-type training median.
- Combined rule: statistical OR adapted contextual flag.

The contextual rule is an adaptation, not a reproduction of the original cloud rule. PaySim does not contain CPU or memory utilization.