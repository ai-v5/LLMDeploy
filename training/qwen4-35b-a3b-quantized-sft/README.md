# Qwen4-35B-A3B 的 MXFP4 与 VQ4 全参 SFT

用单机 8 张 Ascend 950DT 对 Qwen4-35B-A3B 做纯文本全参监督微调。任务为 SemEval-2026 Task 11 Subtask 1 的英语三段论有效性判断。训练只计算助手回答位置的损失。固定数据与解码，按开发集正确率选检查点，同分取较早的步数。

| 路线 | 专家前向 | 参数更新 | 步数与调度 |
| --- | --- | --- | --- |
| MXFP4 | 动态 E2M1 权重、E4M3 激活，原生 W4A8，BF16 输出 | FP32 主权重和 AdamW 状态 | 99 步，8 步线性预热，峰值学习率 `3e-6` |
| VQ4 | 固定码本和尺度约束专家权重，反解为 BF16 参加矩阵乘法 | FP32 专家主权重在 CPU 上更新，每步重新选码 | 64 步，8 步线性预热，非专家 `3e-6`、W2 专家 `2e-4`、其余专家 `2e-5` |

两路的专家反向矩阵乘法均使用 BF16。FSDP2 参数计算类型为 BF16，梯度归约为 FP32。PLE n-gram 表按词表行在 8 个 CPU rank 上分片，FP32 更新，BF16 查表结果送入模型。

## 运行环境与权重

使用 Python 3.12、支持 FSDP2 的 PyTorch 与其配套 TorchNPU、Transformers `5.26.0`、NumPy、Safetensors、tiktoken 和 xgrammar。设备侧验证使用 CANN `9.3.0.P253`。MXFP4 路线需要 CANN 提供 `npu_dynamic_mx_quant` 与支持 E2M1 权重的 `npu_quant_matmul`。每个进程使用一张已获授权的健康 Ascend 950DT。

MXFP4 使用 [官方 Qwen4 FP8 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) 反量化得到的 BF16 训练权重。使用 [已有配方的权重准备步骤](../qwen4-35b-a3b-text-lora/README.md#准备权重与数据) 校验官方文件并运行 `prepare_bf16`。VQ4 使用 [已发布的同格式未微调底座](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-PTQ)，包括 `text-base/` 与 `experts/`。下载后从包根目录执行 `sha256sum -c SHA256SUMS`。

## 固定训练数据

从 [SemEval 官方仓](https://github.com/neuro-symbolic-ai/semeval_2026_task_11/tree/6f71ea846770f9418c7d2845ec6c25e59f885bd7) 检出对应版本。从本仓根目录设置 `SEMEVAL_SOURCE`、`FP8_SOURCE` 与 `TOKENS` 为绝对路径，然后运行共享的数据准备工具。

```bash
root="$PWD/training"
python3 "$root/qwen4-35b-a3b-text-lora/prepare_data.py" \
  --semeval "$SEMEVAL_SOURCE" --model "$FP8_SOURCE" --output "$TOKENS"
export PYTHONPATH="$root/qwen4-35b-a3b-text-lora${PYTHONPATH:+:$PYTHONPATH}"
recipe="$root/qwen4-35b-a3b-quantized-sft"
```

全局 batch 为 8。MXFP4 用 792 条训练样本，VQ4 用同一顺序的前 512 条。160 条开发样本用于选择检查点。官方独立测试保留 191 条。

## 运行与导出

设置 `BF16` 指向准备好的 BF16 权重，`VQ4_PTQ` 指向 VQ4-PTQ 包，`RUN` 指向本次运行的独立目录。两条路线的命令可以分别运行。各条路线的训练输出和打包输出需要使用新目录。

```bash
export HF_HUB_OFFLINE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=1

torchrun --standalone --nproc-per-node=8 "$recipe/train.py" --mode mxfp4 \
  --weights "$BF16" --data "$TOKENS" --export "$RUN/mxfp4-shards"
torchrun --standalone --nproc-per-node=8 "$recipe/export_mxfp4.py" \
  --source "$BF16" --shards "$RUN/mxfp4-shards" --output "$RUN/mxfp4-export"

torchrun --standalone --nproc-per-node=8 "$recipe/train.py" --mode vq4 \
  --weights "$VQ4_PTQ/text-base" --experts "$VQ4_PTQ/experts" \
  --data "$TOKENS" --export "$RUN/vq4-shards"
python3 "$recipe/export_checkpoint.py" --source "$VQ4_PTQ/text-base" \
  --ranks "$RUN/vq4-shards" --experts "$VQ4_PTQ/experts" --output "$RUN/vq4-export"
```

打包输出包含 `text-base/`、`experts/` 和 `model-bundle.json`。MXFP4 导出逐 rank 回读打包权重，与同一输入的训练用原生量化投影做对照。VQ4 导出在原精度分配下保留码本与尺度编码，写入训练选中的专家码字。分片为导出所需的模型参数，完整优化器状态续训不属于这份配方。

发布版的独立测试使用相同格式的未微调底座，成绩和评分口径见 [MXFP4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-MXFP4-SFT) 和 [VQ4-SFT](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-SFT) 模型卡。
