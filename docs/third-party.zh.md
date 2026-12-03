# 许可与第三方声明

LLMDeploy 的原创脚本、文档和修改采用 [AGPL-3.0-only](../LICENSE)。包含上游代码的补丁继续适用上游许可及版权声明。完整的文件清单、上游提交和版权声明见[英文原文](../THIRD_PARTY_NOTICES.md)。

| 上游项目 | 本仓补丁涉及的内容 | 许可 |
| --- | --- | --- |
| vLLM | 模型 runner 的 eager fallback | Apache License 2.0 |
| vLLM Ascend | decoder prefill trimming | Apache License 2.0 |
| DeepInfer Ascend fork | 910B ModelSlim、EP16 resident experts 和 W4A8 源码改动 | Apache License 2.0 |
| deepseek-recipe | DeepInfer 配方引用的协议与解析依赖 | MIT |

应用补丁时保留上游版权、SPDX、许可和署名信息。[Apache License 2.0 原文](../licenses/Apache-2.0.txt)随仓库提供。

模型权重、完整上游仓库、驱动、二进制依赖和容器镜像由使用者另行获取，并适用各自的授权与使用条款。
