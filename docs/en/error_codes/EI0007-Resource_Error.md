# EI0007 Resource_Error

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: memory location, memory size.

```text
Failed to allocate resource %s with info %s. Reason: Resources are exhausted.
```

Error example:

```text
Failed to allocate resource HostMemory with info size:8928 bytes. Reason: Resources are exhausted.
```

## Possible Cause

The communication resources (such as QPs, streams, links, and memory) of the NPU or host are used up.

## Solution

1. Check the resource type and information in the error message, and release the communication resources that are no longer used, for example, destroy the idle communicators.
2. Reduce the number of processes or communication domains on the node and retry.
