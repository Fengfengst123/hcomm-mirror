# EI0004 File_Operation_Error_Parse

## 错误信息

报错格式如下，占位符%s的含义依次为文件名、报错原因：

```text
Failed to parse the ranktable file %s. Reason: %s
```

报错示例如下：

```text
Failed to parse the ranktable file /home/HCCL_TEST/sess_run/rankta/intra_rank_table_2rank_v1.json. Reason: The rankTable file path does not exist, the permission is insufficient, or the JSON format is incorrect.
```

## 可能原因

1. rank table文件不存在、权限不足或JSON格式错误。
2. rank table文件内容与实际环境不匹配，例如rank信息错误。

## 解决方法

1. 根据错误提示中的文件路径和原因，确认rank table文件存在、可读且符合JSON格式。
2. 检查rank table文件内容，确认文件中的服务器、设备信息与实际环境一致。
