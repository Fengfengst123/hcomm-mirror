# EI0001 Config_Error_Invalid_Environment_Variable

## 错误信息

报错格式如下，占位符%s的含义依次为环境变量值、环境变量名、报错原因：

```text
Value %s for environment variable %s is invalid. Expected value: %s.
```

报错示例如下：

```text
Value 2147483648 for environment variable HCCL_EXEC_TIMEOUT is invalid. Expected value: a number greater than or equal to 0s and less than or equal to 2147483647s.
```

## 可能原因

1. 环境变量的取值不满足格式或取值范围要求。
2. 该环境变量不适用于当前产品或版本。

## 解决方法

1. 根据错误提示中的环境变量名、输入值和期望值，将环境变量设置为有效值后重试。
2. 更多排查方法请参考[昇腾社区文档中心](https://www.hiascend.com/document)，搜索关键字“EI0001”。
