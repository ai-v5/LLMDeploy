# Qwen4-35B-A3B 纯文本 LoRA

在单机 8 张 Ascend 950DT 上，用官方 Qwen4-35B-A3B-FP8 checkpoint 初始化冻结的 BF16 底座，通过 TorchTitan 的 FSDP2 更新文本注意力 LoRA，再导出可由 vLLM-Ascend 原生 FP8 路径加载的模型。训练目标为 SemEval-2026 Task 11 Subtask 1 的英语三段论有效性识别。

## 固定环境与输入

| 项目 | 固定版本 |
| --- | --- |
| [官方 Qwen4 FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | `4d35041fcd017a5608bd83bb65388757919d029c` |
| [TorchTitan-Ascend Qwen4 适配](https://gitcode.com/Ascend/torchtitan-ascend/merge_requests/381) | `f400bad5168ea5af7722607237bf64dcc4891a0c`，基线 `6cde7c47b7bd8f8be26b59251b195f35226b16c5` |
| TorchTitan 0.4.0 | `45e33cd413b64cb37a7840cfd3c9765d3c639ae1` |
| 运行库 | Python 3.12、PyTorch `2.15.0+cpu`、TorchNPU `1a25e6bedae48ed57ad2e5c2486d7242d2cea305` 和配套源码补丁、Transformers `5.26.0`、`tiktoken` |
| [SemEval 官方数据](https://github.com/neuro-symbolic-ai/semeval_2026_task_11/tree/6f71ea846770f9418c7d2845ec6c25e59f885bd7) | `6f71ea846770f9418c7d2845ec6c25e59f885bd7` |

训练环境的 CANN、驱动、TorchNPU 与 Triton-Ascend 构建按[固定基线的安装指南](https://gitcode.com/Ascend/torchtitan-ascend/blob/6cde7c47b7bd8f8be26b59251b195f35226b16c5/INSTALL.md)和检出的 `INSTALL.md` 核对。训练与推理使用各自的依赖环境。更换依赖后，应分别验证前反向、续训和原生 FP8 加载。

在独立的 Linux ARM64 工作目录准备框架源码和 Python 环境。安装时将框架源码指向下面两个固定提交。

```bash
git clone --no-checkout https://gitcode.com/Ascend/torchtitan-ascend.git torchtitan-ascend
git -C torchtitan-ascend fetch origin refs/merge-requests/381/head
git -C torchtitan-ascend checkout --detach f400bad5168ea5af7722607237bf64dcc4891a0c
git clone --no-checkout https://github.com/pytorch/torchtitan.git torchtitan
git -C torchtitan checkout --detach 45e33cd413b64cb37a7840cfd3c9765d3c639ae1
```

## 准备权重与数据

从 LLMDeploy 仓库根目录执行。设置 `FP8_SOURCE`、`SEMEVAL_SOURCE` 和 `RUN_DIR` 为绝对路径。`RUN_DIR` 放在工作区外的可写磁盘，给 BF16 底座、DCP checkpoint 和候选导出留出空间。数据、权重和运行结果留在该目录。

```bash
set -e
: "${FP8_SOURCE:?}" "${SEMEVAL_SOURCE:?}" "${RUN_DIR:?}"
export RECIPE_DIR="$PWD/training/qwen4-35b-a3b-text-lora"
export PYTHONPATH="$RECIPE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export QWEN4_BF16_WEIGHTS="$RUN_DIR/bf16"
export QWEN4_SFT_TOKEN_DATA="$RUN_DIR/tokens/logic-train.jsonl"
export QWEN4_SFT_CONTEXT_LENGTH=256
mkdir -p "$RUN_DIR"

hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c --local-dir "$FP8_SOURCE"
git clone --no-checkout https://github.com/neuro-symbolic-ai/semeval_2026_task_11.git "$SEMEVAL_SOURCE"
git -C "$SEMEVAL_SOURCE" checkout --detach 6f71ea846770f9418c7d2845ec6c25e59f885bd7

model_manifest=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/model-files.json
python3 scripts/verify_model.py --root "$FP8_SOURCE" --manifest "$model_manifest" --full
python3 - "$model_manifest" "$RUN_DIR/official-fp8.sha256" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_bytes())
shards = sorted((item["path"], item["sha256"]) for item in manifest["files"]
                if item["path"].endswith(".safetensors"))
data = "".join(f"{digest}  {name}\n" for name, digest in shards).encode()
expected = "dc930bbb60fb864a4562b0cfae2e7ad8668d20cc20e74e967ceaf86485cbf19b"
if len(shards) != 33 or hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("Unexpected Qwen4 FP8 shard manifest")
Path(sys.argv[2]).write_bytes(data)
PY

export HF_HUB_OFFLINE=1
python3 -m torchtitan_ascend.models.qwen4.prepare_bf16 \
  --source "$FP8_SOURCE" --manifest "$RUN_DIR/official-fp8.sha256" --output "$QWEN4_BF16_WEIGHTS"
python3 "$RECIPE_DIR/prepare_data.py" --semeval "$SEMEVAL_SOURCE" \
  --model "$FP8_SOURCE" --output "$RUN_DIR/tokens"
```

数据脚本核对两个官方源文件的 SHA-256，删除训练侧两条与测试题重复的正文，保留 160 条开发题，按每步 8 条的全局 batch 选用 792 条训练样本。官方 191 条测试题完整保留。训练及评测提示用同一官方 tokenizer 生成。

## 训练、续训与导出

加载训练环境的 CANN，确认训练进程只看到已授权的 8 张空闲且健康的 NPU。使用同一个输出目录按顺序训练和续训。当前上下文为 256，LoRA rank 8、alpha 16，学习率 `3e-5`。训练只在助手答案位置计算损失。

```bash
set -euo pipefail
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
# 如需恢复，先核对 trainer/checkpoint 目录的最新步骤，并从对应的下一阶段继续。
for step in 24 60 99; do
  QWEN4_STOP_STEP="$step" python3 -m torch.distributed.run --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
    -m torchtitan_ascend.train --module train_recipe --config qwen4_semeval_lora \
    --output-dir "$RUN_DIR/trainer"
  python3 -m torchtitan_ascend.models.qwen4.export_fp8 \
    --source "$FP8_SOURCE" --manifest "$RUN_DIR/official-fp8.sha256" \
    --checkpoint "$RUN_DIR/trainer/checkpoint/step-$step" \
    --output "$RUN_DIR/native-step-$step" --rank 8 --alpha 16
done
```

每个候选导出在下一段续训前完成。核对导出目录的 `qwen4_fp8_lora_export.json`，其中记录 80 个 BF16 投影的合并范围，并校验原始 FP8 张量和量化尺度保留原样。

## 开发集选择与配对评测

使用支持 Qwen4 block-FP8 的相同 vLLM-Ascend 环境，在两个独立回环端口分别加载官方原版和候选导出模型。环境可参考 [LLMDeploy 的 Qwen4 FP8 部署配方](../../docs/deployments/a5/950dt/vllm-qwen4-fp8.md)。在服务日志确认两组都走原生 FP8 路径。两组服务配置固定 `--served-model-name qwen4-text-lora`、`--tokenizer-mode qwen4`、`--dtype bfloat16`、`--max-model-len 4096`、`--language-model-only` 和 `--additional-config '{"fp8_mode":"native","enable_fused_mc2":0}'`。

将 `BASE_ENDPOINT` 与 `LORA_ENDPOINT` 指向两个服务的地址。同一开发集上分别评测第 24、60、99 步，按开发集准确率选择 checkpoint，同分选择早一步。下例是第 99 步的开发集命令。

```bash
python3 "$RECIPE_DIR/evaluate.py" --data "$RUN_DIR/tokens/logic-dev.jsonl" \
  --baseline "$BASE_ENDPOINT" --adapter "$LORA_ENDPOINT" --output "$RUN_DIR/dev-step-99.json"
```

冻结候选后，把 `LORA_ENDPOINT` 指向选中模型，一次性对照完整官方测试集。脚本对两组提交完全相同的提示 token，使用贪心解码、最多 8 个生成 token 和二值答案提取，输出整体正确数、百分点差和逐题配对记录。

```bash
python3 "$RECIPE_DIR/evaluate.py" --data "$RUN_DIR/tokens/logic-test.jsonl" \
  --baseline "$BASE_ENDPOINT" --adapter "$LORA_ENDPOINT" --output "$RUN_DIR/test-paired.json"
```
