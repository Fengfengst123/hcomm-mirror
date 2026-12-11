# EI0003 Invalid_Argument_Collective_Communication_Operator

## 错误信息

报错格式如下，占位符%s的含义依次为算子名、参数值、参数名、期望值：

```text
Failed to verify parameters of operator %s. Value %s for parameter %s is invalid. The expected value is %s.
```

报错示例如下：

```text
Failed to verify parameters of operator CheckRankID. Value 1sfa for parameter rank_id is invalid. The expected value is a non-negative decimal number.
```

## 可能原因

1. 传给集合通信算子的参数值不满足要求，例如数据类型不支持或count为0。
2. 传给算子的指针为空。

## 解决方法

1. 根据错误提示中的算子名、参数名、输入值和期望值，修改训练脚本中的参数后重试。
2. 更多排查方法请参考[昇腾社区文档中心](https://www.hiascend.com/document)，搜索关键字“EI0003”。
