# Hy4-flash 在昇腾 950DT 上的历史部署记录

这份记录保留 Hy4-flash 在昇腾 950DT 单机八卡上的 BF16 启动配置和验收范围。历史记录确认八个 rank 完成图捕获，服务通过了合成文本请求。当前公开资料只覆盖这套配置和工件指纹，复现还需要找回对应的运行镜像、源码和权重版本。

## 启动配置

| 配置项 | 历史配置 |
| --- | --- |
| 设备与主机架构 | 昇腾 950DT，单机 8 卡，arm64 |
| 运行时 | CANN 9.3.0、vLLM `0.34.1.dev0+g62d4bc3c7` |
| 模型与并行 | BF16，TP=8，DP=1，启用专家并行 |
| 调度与解码 | `max_model_len=524288`，`max_num_seqs=2`，普通解码 |
| 图模式 | `cudagraph_mode=PIECEWISE`，`VLLM_USE_BREAKABLE_CUDAGRAPH=1` |
| 注意力 | `vllm_ascend.attention.mla_v1.AscendMLABackend` |

启动器设置了 `HY4_PREFILL_SINK=1`、`HY4_ATTN_OP_SPLIT=1`、`HY4_ALLOW_ENGRAM=1`、`HY4_ASCEND_MLA=1`、`HY4_ASCEND_MLA_STRICT=1` 和 `HY4_GPU_MEMORY_UTILIZATION=0.95`。历史运行镜像的本地配置 ID 是 `sha256:a142c5e748ee0ae64dd423efc41cfea5723026a285075ba027ca58c57af6470a`。重新获取镜像需要可拉取的仓库摘要，或可校验的镜像归档。

## 权重和原生适配文件

腾讯公开的 [`tencent/Hy4-flash` BF16 快照](https://huggingface.co/tencent/Hy4-flash/tree/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e)可作为候选。其权重索引记录了 148 个分片，`metadata.total_size` 为 `440520833910` 字节。历史部署记录的索引也是 148 个分片，总大小为 `440521065214` 字节，对应的模型 revision 尚未确定。使用公开快照时要按新权重版本验收。

运行时适配由以下两个文件组成。SHA-256 对应原始文件字节，校验时保留原始行尾。

| 文件 | SHA-256 |
| --- | --- |
| `flash_ascend.py` | `3eb37037f6dc93b56edaa4159daf10a3afa4575da27ae7d3c0a05073928a6f8c` |
| `ascend_indexer.py` | `d9f28c7dcb1837a8d4b3b664f1478a95b961449c669cb586b7c37b0feed83aee` |

两个文件应配套使用，并核对源码基线和许可证。运行时在原生索引器无法初始化时可以回退到稠密因果索引桩，服务仍可能成功启动。确认实际索引路径后再评估长上下文，稠密路径的注意力计算量随序列长度平方增长。

## 重新验收

1. 固定目标权重 revision、运行镜像和原生适配文件，逐项核对工件。
2. 启动普通解码档，确认八个 rank 就绪、捕获 `PIECEWISE` 图，并检查实际注意力和索引器路径。
3. 分别发起普通和 SSE 合成文本请求，检查输出内容和结束状态。按目标负载进一步验收上下文长度，并为输出预留 token。历史 `524288` 是配置上限，历史验收范围为启动和合成生成。
