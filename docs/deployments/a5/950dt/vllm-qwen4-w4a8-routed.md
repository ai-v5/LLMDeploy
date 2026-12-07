# Qwen4-35B-A3B routed W4A8 加载配方

适用于从 [Qwen4-35B-A3B 官方 FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) 转换的 routed W4A8 checkpoint。补丁为主模型 0–39 层的路由专家选择 vLLM Ascend 的 `W4A8_MXFP` MoE 实现，读取 MXFP4 专家权重并使用 MXFP8 激活。共享专家、注意力、PLE 和 MTP 沿用基础模型的加载路径。

## 构建镜像

在 ARM64 主机准备昇腾驱动和 Ascend Docker Runtime。从 LLMDeploy 仓库根目录用固定提交中的两份配方构建派生镜像。

```bash
recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed
base_recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8
git archive 8bd1a103b097777727e89bce1de5034d7b90bb4a "$base_recipe" "$recipe" |
  docker build --platform linux/arm64 -f "$recipe/Dockerfile" -t llmdeploy-qwen4-w4a8:950dt -
```

构建复用 [官方 FP8 基础补丁](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch)。随后应用 [路由专家补丁](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/runtime.patch)，并用 [清单](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/patch-files.json) 校验源文件变更前后的 SHA-256。

## 加载权重

将 `MODEL_DIR` 设为 routed W4A8 的完整快照目录，用 `npu-smi info` 选一张空闲 950DT。示例使用物理卡 `0`，服务监听 `127.0.0.1:8000`。入口核对模型索引的 SHA-256 后启用路由专家补丁。[固定启动参数](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/recipe.json)

```bash
export MODEL_DIR=/srv/models/Qwen4-35B-A3B-Ascend-W4A8
export NPU_ID=0 PORT=8000
(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)
mkdir -p "$PWD/local/qwen4-w4a8-extensions"
docker run -d --name qwen4-w4a8 --restart=no --runtime=ascend --network host --shm-size=8g \
  -e "ASCEND_VISIBLE_DEVICES=$NPU_ID" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PORT \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TORCH_EXTENSIONS_DIR=/qwen4-ext \
  -v "$MODEL_DIR:/model:ro" -v "$PWD/local/qwen4-w4a8-extensions:/qwen4-ext" \
  llmdeploy-qwen4-w4a8:950dt
```

## 验收

引擎就绪后，确认启动日志中有 40 个不同主模型层的 `W4A8_MXFP routed expert selected`，再验证生成。

```bash
curl -fsS "http://127.0.0.1:${PORT:-8000}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-w4a8-routed","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":24}'
```

生成结果应为 `42`。更换模型、镜像或补丁后，重新执行校验和生成。
