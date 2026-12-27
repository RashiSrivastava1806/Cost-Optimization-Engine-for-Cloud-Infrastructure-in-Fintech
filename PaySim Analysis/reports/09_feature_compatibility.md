# FinOptiCloud–PaySim Feature Compatibility Assessment

This assessment identifies which FinOptiCloud features have meaningful PaySim counterparts.

| FinOptiCloud feature | PaySim feature | Compatibility | Explanation |
|---|---|---|---|
| Total_Cost_INR | amount | Adaptable | Both are monetary quantities, but cloud expenditure and transaction value have different meanings. |
| Usage_Quantity | No direct equivalent | Not transferable | PaySim does not provide cloud resource consumption quantities. |
| CPU_Utilization | No equivalent | Not transferable | PaySim does not contain CPU utilization measurements. |
| Memory_Utilization | No equivalent | Not transferable | PaySim does not contain memory utilization measurements. |
| Network_Inbound_Data_Bytes | No direct equivalent | Not transferable | Transaction records do not provide equivalent cloud network telemetry. |
| Network_Outbound_Data_Bytes | No direct equivalent | Not transferable | Transaction records do not provide equivalent cloud network telemetry. |
| Cost_per_Hour | No direct equivalent | Not transferable | The available transaction records do not represent cloud resource cost over time. |
| Cost_per_Usage_Unit | No direct equivalent | Not transferable | PaySim does not contain the corresponding resource usage denominator. |
| Service_Name | type | Adaptable grouping | Transaction type can define groups, but it is not semantically equivalent to a cloud service. |
| Service_Median_Cost | Median amount by transaction type | Adaptable benchmark | A training-only transaction-type median can provide a contextual amount benchmark. |
| Resource_ID | nameOrig / nameDest | Not directly transferable | These are transaction participant identifiers with different entity semantics. |
| Usage_Start_Date | step | Partially adaptable | Both provide temporal information, but step is an integer simulation time index rather than a timestamp. |

## Interpretation

The statistical IQR and Z-score procedures can be applied to compatible numerical PaySim variables.
The cloud-specific contextual rule cannot be reproduced unchanged because PaySim has no CPU or memory utilization measurements.
Transaction type and transaction amount provide a possible adapted contextual screening rule, but they are not equivalent to cloud service and cost.

This mapping establishes feature-level compatibility, not proof of detector transferability.