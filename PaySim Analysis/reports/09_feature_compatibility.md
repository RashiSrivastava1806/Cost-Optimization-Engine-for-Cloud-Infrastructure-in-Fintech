# FinOptiCloud–PaySim Feature Compatibility Assessment

| FinOptiCloud feature | PaySim feature | Compatibility | Explanation |
|---|---|---|---|
| Total_Cost_INR | amount | Adaptable | Both represent monetary quantities, but their meanings differ. |
| Usage_Quantity | No direct equivalent | Not transferable | PaySim has no cloud resource consumption quantity. |
| CPU_Utilization | No equivalent | Not transferable | PaySim contains no CPU utilization measurements. |
| Memory_Utilization | No equivalent | Not transferable | PaySim contains no memory utilization measurements. |
| Network_Inbound_Data_Bytes | No direct equivalent | Not transferable | PaySim has no equivalent cloud network telemetry. |
| Network_Outbound_Data_Bytes | No direct equivalent | Not transferable | PaySim has no equivalent cloud network telemetry. |
| Cost_per_Hour | No direct equivalent | Not transferable | PaySim does not represent cloud resource cost over time. |
| Cost_per_Usage_Unit | No direct equivalent | Not transferable | PaySim has no equivalent resource usage denominator. |
| Service_Name | type | Adaptable grouping | Transaction type can define groups but is not equivalent to a cloud service. |
| Service_Median_Cost | Median amount by transaction type | Adaptable benchmark | A training-only transaction-type median can provide a contextual benchmark. |
| Resource_ID | nameOrig / nameDest | Not directly transferable | Transaction participant identifiers have different entity semantics. |
| Usage_Start_Date | step | Partially adaptable | Both provide temporal information, but step is a simulation time index. |

## Interpretation

IQR and Z-score procedures can be applied to compatible numerical PaySim variables.
The original cloud contextual rule cannot be reproduced unchanged because PaySim has no CPU or memory utilization measurements.
Transaction type and transaction amount provide an adapted contextual screening rule, not an equivalent reproduction of the original rule.

Feature compatibility does not establish detector transferability.