# EI0003 Invalid_Argument_Collective_Communication_Operator

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: operator name, parameter value, parameter name, expected value.

```text
Failed to verify parameters of operator %s. Value %s for parameter %s is invalid. The expected value is %s.
```

Error example:

```text
Failed to verify parameters of operator CheckRankID. Value 1sfa for parameter rank_id is invalid. The expected value is a non-negative decimal number.
```

## Possible Cause

1. The parameter value passed to the collective communication operator does not meet the requirement, for example, the data type is not supported or the count is 0.
2. The pointer passed to the operator is null.

## Solution

1. Check the operator name, parameter name, entered value and expected value in the error message, then modify the parameters in the training script and retry.
2. For detailed troubleshooting guidance, search for the keyword "EI0003" on [Ascend Community Documentation Center](https://www.hiascend.com/document).
