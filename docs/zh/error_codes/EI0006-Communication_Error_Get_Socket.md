# EI0006 Communication_Error_Get_Socket

## 错误信息

报错格式如下，占位符%s表示报错原因：

```text
Getting socket times out. Reason: %s
```

报错示例如下：

```text
Getting socket times out. Reason: 
This node (server 192.168.200.100, device ID 1) detects that srcRank (server 192.168.200.100, device ID 1) fails to connect to dstRank (server 192.168.200.100, device ID 0). Continue to analyze the fault based on the logs of srcRank and dstRank.1. If the link setup timeout is reported on both ends, check the network connectivity between the two ends.2. If dstRank reports other exceptions, locate the cause based on the exception information of dstRank.3. If dstRank does not report any error, the possible cause is that the service process is suspended or exits in advance.
```

## 可能原因

1. 对端rank未在超时时间内响应连接请求。
2. 本端与对端节点之间的网络异常，或HCCL_SOCKET_IFNAME环境变量配置错误。

## 解决方法

1. 确认通信涉及的所有rank均已启动，对端节点进程运行正常。
2. 根据错误提示中的原因，排查两端节点之间的网络连通性。
3. 检查HCCL_SOCKET_IFNAME环境变量配置是否正确、网卡是否正常。
