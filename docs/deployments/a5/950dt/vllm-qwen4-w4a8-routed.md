# Qwen4-35B-A3B routed W4A8 加载配方

适用于从 [Qwen4-35B-A3B 官方 FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) 转换的 routed W4A8 checkpoint。补丁为主模型 0–39 层的路由专家选择 vLLM Ascend 的 `W4A8_MXFP` MoE 实现，读取 MXFP4 专家权重并使用 MXFP8 激活。共享专家、注意力、PLE 和 MTP 沿用基础模型的加载路径。

## 构建和启动

在 ARM64 主机准备 [官方 FP8 配方所用的固定镜像和设备挂载](vllm-qwen4-fp8.md)。从仓库根目录用当前提交中的两份配方构建派生镜像。

```bash
recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed
base_recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8
git archive HEAD "$base_recipe" "$recipe" |
  docker build --platform linux/arm64 -f "$recipe/Dockerfile" -t llmdeploy-qwen4-w4a8:950dt -
```

构建复用 [官方 FP8 基础补丁](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch)。随后应用 [路由专家补丁](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/runtime.patch)，并用 [清单](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/patch-files.json) 校验源文件变更前后的 SHA-256。

将完整的 routed W4A8 快照目录作为 `MODEL_DIR`，按[基础配方的设备绑定命令](vllm-qwen4-fp8.md#绑定一张空闲卡)以只读方式挂载到 `/model`，并使用派生镜像 `llmdeploy-qwen4-w4a8:950dt`。入口核对模型索引的 SHA-256，成功后启用路由专家补丁。用模型分发方提供的文件校验值核对所有权重分片。[固定启动参数](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/recipe.json)采用单卡文本模式与设备端 PLE。

## 验收

引擎就绪后，确认启动日志中有 40 个不同主模型层的 `W4A8_MXFP routed expert selected`，再验证生成。

```bash
curl -fsS "http://127.0.0.1:${PORT:-8000}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-w4a8-routed","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":24}'
```

生成结果应为 `42`。更换模型、镜像或补丁后，重新执行校验和生成。
