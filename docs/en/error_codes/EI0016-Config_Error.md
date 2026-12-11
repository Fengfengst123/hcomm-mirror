# EI0016 Config_Error

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: configuration value, configuration item name, expected value.

```text
Value %s for config %s is invalid. Expected value: %s.
```

Error example:

```text
Value Disable for config "tls" is invalid. Expected value: "All ranks are consistent. Current status: rankList for enabled tls:[80.48.25.34/0]; rankList for disabled tls:[80.48.25.34/1,2,3,4,5,6,7]; rankList for query failure tls:N/A".
```

## Possible Cause

1. The value of the configuration item does not meet the format or range requirement.
2. The communication-related configuration of the local rank is inconsistent with that of other ranks.

## Solution

1. Check the configuration item name, the entered value and the expected value in the error message, then set the configuration item to a valid value and retry.
2. Ensure that the communication-related configuration items are consistent on all ranks.
