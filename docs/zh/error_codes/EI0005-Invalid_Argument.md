# EI0005 Invalid_Argument

## 错误信息

报错格式如下，占位符%s的含义依次为算子名、参数名、本端参数值、对端参数值：

```text
The parameters of operator %s are inconsistent between ranks, parameter %s is %s on the local rank and %s on the remote rank.
```

报错示例如下：

```text
The parameters of operator HcomAllReduce are inconsistent between ranks, parameter count is 2176 on the local rank and 4224 on the remote rank.
```

## 可能原因

1. 本端rank与远端rank的同一通信算子参数值（如数据类型、数据量count、算子类型）不一致。
2. 不同rank调用的通信算子不一致，或调用顺序不一致。

## 解决方法

1. 根据错误提示中的参数名及两端取值，确保本端与远端rank使用相同的参数值。
2. 检查训练脚本，确保所有rank以相同的顺序调用相同的通信算子。
3. 更多排查方法请参考[昇腾社区文档中心](https://www.hiascend.com/document)，搜索关键字“EI0005”。
