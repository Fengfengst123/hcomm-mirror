# EI0001 Config_Error_Invalid_Environment_Variable

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: environment variable value, environment variable name, expected value.

```text
Value %s for environment variable %s is invalid. Expected value: %s.
```

Error example:

```text
Value 2147483648 for environment variable HCCL_EXEC_TIMEOUT is invalid. Expected value: a number greater than or equal to 0s and less than or equal to 2147483647s.
```

## Possible Cause

1. The value of the environment variable does not meet the format or range requirement.
2. The environment variable is not applicable to the current product or version.

## Solution

1. Check the environment variable name, the entered value and the expected value in the error message, then set the environment variable to a valid value and retry.
2. For detailed troubleshooting guidance, search for the keyword "EI0001" on [Ascend Community Documentation Center](https://www.hiascend.com/document).
