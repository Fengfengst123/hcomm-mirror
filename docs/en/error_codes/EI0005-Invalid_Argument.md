# EI0005 Invalid_Argument

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: operator name, parameter name, local parameter value, remote parameter value.

```text
The parameters of operator %s are inconsistent between ranks, parameter %s is %s on the local rank and %s on the remote rank.
```

Error example:

```text
The parameters of operator HcomAllReduce are inconsistent between ranks, parameter count is 2176 on the local rank and 4224 on the remote rank.
```

## Possible Cause

1. The parameter values (such as data type, data count, and operator type) of the same communication operator are inconsistent between the local rank and the remote rank.
2. The communication operators called by different ranks are inconsistent, or the calling sequence is inconsistent.

## Solution

1. Check the parameter name and the values on both ends in the error message, and ensure that the local and remote ranks use the same parameter values.
2. Check the training script to ensure that all ranks call the same communication operators in the same sequence.
3. For detailed troubleshooting guidance, search for the keyword "EI0005" on [Ascend Community Documentation Center](https://www.hiascend.com/document).
