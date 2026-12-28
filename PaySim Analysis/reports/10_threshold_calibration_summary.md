# PaySim Domain-Specific Threshold Calibration

Validation-only comparison of type-specific amount-ratio thresholds.

- Validation transactions: 980,416
- Validation fraud cases: 564
- Type medians and amount ratios were prepared using training data.
- Validation labels were used to compare candidate thresholds.
- Held-out test data was not used for calibration.

## Best candidate by validation F1

cash_out_threshold        5.000000
transfer_threshold        8.000000
alerts                 6259.000000
true_positives          132.000000
false_positives        6127.000000
false_negatives         432.000000
precision                 0.021090
recall                    0.234043
f1                        0.038693
false_positive_rate       0.006253
alert_rate_pct            0.638402

## Existing detector comparison

                detector  alerts  true_positives  false_positives  precision   recall       f1
Statistical_Anomaly_Flag  298862             349           298513   0.001168 0.618794 0.002331
 Adapted_Contextual_Flag  443481             306           443175   0.000690 0.542553 0.001378
   Combined_Anomaly_Flag  591146             367           590779   0.000621 0.650709 0.001240

## Top 10 threshold combinations

 cash_out_threshold  transfer_threshold  alerts  true_positives  false_positives  false_negatives  precision   recall       f1  false_positive_rate  alert_rate_pct
                5.0                 8.0    6259             132             6127              432   0.021090 0.234043 0.038693             0.006253        0.638402
                8.0                 8.0    5939             104             5835              460   0.017511 0.184397 0.031985             0.005955        0.605763
                5.0                 5.0   11427             143            11284              421   0.012514 0.253546 0.023851             0.011516        1.165526
                8.0                 5.0   11107             115            10992              449   0.010354 0.203901 0.019707             0.011218        1.132886
                5.0                 3.0   20934             171            20763              393   0.008169 0.303191 0.015908             0.021190        2.135216
                3.0                 8.0   20646             164            20482              400   0.007943 0.290780 0.015464             0.020903        2.105841
                8.0                 3.0   20614             143            20471              421   0.006937 0.253546 0.013505             0.020892        2.102577
                3.0                 5.0   25814             175            25639              389   0.006779 0.310284 0.013269             0.026166        2.632964
                5.0                 2.0   31497             185            31312              379   0.005874 0.328014 0.011541             0.031956        3.212616
                3.0                 3.0   35321             203            35118              361   0.005747 0.359929 0.011314             0.035840        3.602654
