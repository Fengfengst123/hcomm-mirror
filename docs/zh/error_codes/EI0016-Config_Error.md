# EI0016 Config_Error

## 错误信息

报错格式如下，占位符%s的含义依次为配置项值、配置项、期望值：

```text
Value %s for config %s is invalid. Expected value: %s.
```

报错示例如下：

```text
Value Disable for config "tls" is invalid. Expected value: "All ranks are consistent. Current status: rankList for enabled tls:[80.48.25.34/0]; rankList for disabled tls:[80.48.25.34/1,2,3,4,5,6,7]; rankList for query failure tls:N/A".
```

## 可能原因

1. 配置项取值不满足格式或取值范围要求。
2. 本端rank的通信相关配置与其他rank不一致。

## 解决方法

1. 根据错误提示中的配置项名称、输入值和期望值，将配置项设置为有效值后重试。
2. 确保所有rank的通信相关配置项一致。
