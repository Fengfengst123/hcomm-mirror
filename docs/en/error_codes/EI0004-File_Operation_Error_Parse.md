# EI0004 File_Operation_Error_Parse

## Symptom

The following is error format. The meanings of the placeholders %s in sequence are: file name, error cause.

```text
Failed to parse the ranktable file %s. Reason: %s
```

Error example:

```text
Failed to parse the ranktable file /home/HCCL_TEST/sess_run/rankta/intra_rank_table_2rank_v1.json. Reason: The rankTable file path does not exist, the permission is insufficient, or the JSON format is incorrect.
```

## Possible Cause

1. The rank table file does not exist, the permission is insufficient, or the JSON format is incorrect.
2. The content of the rank table file does not match the actual environment, for example, the rank information is incorrect.

## Solution

1. Check the file path and the reason in the error message, and ensure that the rank table file exists, is readable, and complies with the JSON format.
2. Check the content of the rank table file and ensure that the server and device information in the file matches the actual environment.
