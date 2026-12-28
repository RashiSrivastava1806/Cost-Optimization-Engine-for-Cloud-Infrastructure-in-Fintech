# Commit 10: False Positive Diagnostic Analysis

## Objective

Investigate the false-positive behaviour of the FinOptiCloud-derived screening rules on PaySim validation data.

Only the validation partition is used in this diagnostic.
The held-out test partition is not used for calibration.

## Overall detector results

                detector  total_alerts  true_positives  false_positives  fraud_precision_pct
Statistical_Anomaly_Flag        298862             349           298513             0.116776
 Adapted_Contextual_Flag        443481             306           443175             0.069000
   Combined_Anomaly_Flag        591146             367           590779             0.062083

## False positives by transaction type

transaction_type                 detector  transactions  fraud_cases  alerts  false_positives  true_positives  false_positive_rate_pct
         CASH_IN Statistical_Anomaly_Flag        217839            0  142417           142417               0                65.377182
         CASH_IN  Adapted_Contextual_Flag        217839            0   89672            89672               0                41.164346
         CASH_IN    Combined_Anomaly_Flag        217839            0  174757           174757               0                80.223009
        CASH_OUT Statistical_Anomaly_Flag        344551          282   76971            76791             180                22.305523
        CASH_OUT  Adapted_Contextual_Flag        344551          282  138271           138081             190                40.108462
        CASH_OUT    Combined_Anomaly_Flag        344551          282  177681           177483             198                51.553582
           DEBIT Statistical_Anomaly_Flag          7080            0    1485             1485               0                20.974576
           DEBIT  Adapted_Contextual_Flag          7080            0    3084             3084               0                43.559322
           DEBIT    Combined_Anomaly_Flag          7080            0    3890             3890               0                54.943503
         PAYMENT Statistical_Anomaly_Flag        327506            0   21164            21164               0                 6.462172
         PAYMENT  Adapted_Contextual_Flag        327506            0  167891           167891               0                51.263488
         PAYMENT    Combined_Anomaly_Flag        327506            0  177993           177993               0                54.348012
        TRANSFER Statistical_Anomaly_Flag         83440          282   56825            56656             169                68.130547
        TRANSFER  Adapted_Contextual_Flag         83440          282   44563            44447             116                53.448856
        TRANSFER    Combined_Anomaly_Flag         83440          282   56825            56656             169                68.130547

## False-positive profiles

                detector  false_positive_count   mean_amount  median_amount  mean_type_ratio  median_type_ratio  mean_iqr_outlier_count  mean_zscore_outlier_count
Statistical_Anomaly_Flag                298513 471683.817135      179230.40         1.801417           1.264973                1.197228                   0.206875
 Adapted_Contextual_Flag                443175 378157.661757      217956.02         2.562933           2.064282                0.432089                   0.078784
   Combined_Anomaly_Flag                590779 309513.693467      157942.17         2.077581           1.735785                0.604944                   0.104531

## Outlier-count distributions

transaction_group       outlier_method  outlier_count  transaction_count  percentage
       Legitimate    IQR_Outlier_Count              0             681339   69.534889
       Legitimate    IQR_Outlier_Count              1             241214   24.617391
       Legitimate    IQR_Outlier_Count              2              55723    5.686879
       Legitimate    IQR_Outlier_Count              3               1576    0.160841
       Legitimate ZScore_Outlier_Count              0             922089   94.104926
       Legitimate ZScore_Outlier_Count              1              53771    5.487665
       Legitimate ZScore_Outlier_Count              2               3992    0.407408
            Fraud    IQR_Outlier_Count              0                215   38.120567
            Fraud    IQR_Outlier_Count              1                 97   17.198582
            Fraud    IQR_Outlier_Count              2                230   40.780142
            Fraud    IQR_Outlier_Count              3                 22    3.900709
            Fraud ZScore_Outlier_Count              0                459   81.382979
            Fraud ZScore_Outlier_Count              1                 90   15.957447
            Fraud ZScore_Outlier_Count              2                 15    2.659574

## Interpretation limitations

- Outlier counts show how many features crossed each threshold, but do not identify which features caused each false positive.
- The current saved predictions do not preserve individual feature-level outlier flags.
- Transaction type is not equivalent to cloud service category.
- False-positive patterns are diagnostic evidence, not proof of the cause of a model error.
- No thresholds are changed in this diagnostic.