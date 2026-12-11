# EI0007 Resource_Error

## 错误信息

报错格式如下，占位符%s的含义依次为内存所在位置、内存大小：

```text
Failed to allocate resource %s with info %s. Reason: Resources are exhausted.
```

报错示例如下：

```text
Failed to allocate resource HostMemory with info size:8928 bytes. Reason: Resources are exhausted.
```

## 可能原因

NPU或主机的通信资源（如QP、stream、链路、内存）已耗尽。

## 解决方法

1. 根据错误提示中的资源类型和信息，释放不再使用的通信资源，例如销毁空闲的通信域。
2. 减少节点上的进程数或通信域数量后重试。
