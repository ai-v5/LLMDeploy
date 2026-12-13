# Qwen4-35B-A3B 的 MXFP8、MXFP4 与 VQ4 全参 SFT

用单机 8 张 Ascend 950DT 对 Qwen4-35B-A3B 做纯文本全参监督微调。任务为 SemEval-2026 Task 11 Subtask 1 的英语三段论有效性判断。训练只计算助手回答位置的损失。固定数据与解码，按开发集正确率选检查点，同分取较早的步数。

| 路线 | 专家前向 | 参数更新 | 步数与调度 |
| --- | --- | --- | --- |
| [MXFP8](#原生-mxfp8) | 从 FP32 主权重直接量化，E4M3 权重和激活，BF16 输出 | CPU 上的 FP32 AdamW，专家反向也用原生 MXFP8 矩阵乘 | 99 步，8 步线性预热，峰值学习率 `3e-6` |
| MXFP4 | 动态 E2M1 权重、E4M3 激活，原生 W4A8，BF16 输出 | FP32 主权重和 AdamW 状态 | 99 步，8 步线性预热，峰值学习率 `3e-6` |
| VQ4 | 固定码本和尺度约束专家权重，反解为 BF16 参加矩阵乘法 | FP32 专家主权重在 CPU 上更新，每步重新选码 | 64 步，8 步线性预热，非专家 `3e-6`、W2 专家 `2e-4`、其余专家 `2e-5` |

MXFP4 和 VQ4 的专家反向矩阵乘法均使用 BF16。三条路线都采用 FSDP2 和 FP32 梯度归约。PLE n-gram 表按词表行在 8 个 CPU rank 上分片，FP32 更新，BF16 查表结果送入模型。

## 运行环境与权重

使用 Python 3.12、支持 FSDP2 的 PyTorch 与其配套 TorchNPU、Transformers `5.26.0`、NumPy、Safetensors、tiktoken 和 xgrammar。设备侧验证使用 CANN `9.3.0.P253`。MXFP4 路线需要 CANN 提供 `npu_dynamic_mx_quant` 与支持 E2M1 权重的 `npu_quant_matmul`。每个进程使用一张已获授权的健康 Ascend 950DT。

MXFP8 和 MXFP4 使用 [官方 Qwen4 FP8 revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) 反量化得到的 BF16 训练权重。使用 [已有配方的权重准备步骤](../qwen4-35b-a3b-text-lora/README.md#准备权重与数据) 校验官方文件并运行 `prepare_bf16`。VQ4 使用 [已发布的同格式未微调底座](https://huggingface.co/ai-v5/Qwen4-35B-A3B-Ascend-2bit-VQ4-PTQ)，包括 `text-base/` 与 `experts/`。下载后从包根目录执行 `sha256sum -c SHA256SUMS`。

## 固定训练数据

从 [SemEval 官方仓](https://github.com/neuro-symbolic-ai/semeval_2026_task_11/tree/6f71ea846770f9418c7d2845ec6c25e59f885bd7) 检出对应版本。从本仓根目录设置 `SEMEVAL_SOURCE`、`FP8_SOURCE` 与 `TOKENS` 为绝对路径，然后运行共享的数据准备工具。

```bash
root="$PWD/training"
python3 "$root/qwen4-35b-a3b-text-lora/prepare_data.py" \
  --semeval "$SEMEVAL_SOURCE" --model "$FP8_SOURCE" --output "$TOKENS"
export PYTHONPATH="$root/qwen4-35b-a3b-text-lora${PYTHONPATH:+:$PYTHONPATH}"
recipe="$root/qwen4-35b-a3b-quantized-sft"
```

全局 batch 为 8。MXFP8 与 MXFP4 用 792 条训练样本，VQ4 用同一顺序的前 512 条。160 条开发样本用于选择检查点。官方独立测试保留 191 条。

## 原生 MXFP8

使用单机 8 卡，`BF16` 指向准备好的训练权重，`RUN` 是独立输出目录。参考实验使用 Python 3.12.13、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、Transformers 5.26.0 和 CANN 9.3.0。镜像的本地内容 ID 为 `sha256:7174df404510a8ec0983fbe73abf8785062c009448f824a906c343cddb343234`。变更软件栈后需重新验证算子和重载。

只对路由专家的 `gate_up_proj` 和 `down_proj` 应用以下规则。注意力、共享专家和其他投影沿用 BF16 计算策略。FP32 主权重由单独的 FSDP2 单元管理，避免外层先将专家权重转为 BF16。

| 矩阵乘 | 输入 | 输出 |
| --- | --- | --- |
| 前向 | X 和 W 量化为 E4M3 | BF16 |
| 输入梯度 dX | dY 和转置后的 W 量化为 E4M3 | BF16 |
| 权重梯度 dW | 在 token 维上对 dY 和 X 同做归一化的 32 点 Hadamard 变换，再量化为 E4M3 | FP32 |

权重的正向和转置方向共享每个 32×32 块的 E8M0 尺度。X 与 dY 沿归约维每 32 个值一组，分别使用 `scale_alg=0` 和 `scale_alg=1`。按专家实际接收的 token 数分桶，补齐到 32 的倍数，补位梯度为零。交叉熵、梯度归约、主参数和 AdamW 状态均为 FP32。

```bash
export HF_HUB_OFFLINE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export HCCL_ALGO='allgather:sole{mesh};reducescatter:sole{mesh}'
export HCCL_CONNECT_TIMEOUT=150
torchrun --standalone --nproc-per-node=8 "$recipe/train.py" --mode mxfp8 \
  --weights "$BF16" --data "$TOKENS" --export "$RUN/mxfp8"
```

训练固定长度 160，每秩种子为 139 加 rank。先以每卡 3 条、最多 8 个新 token 贪心生成开发集答案，在第 24、48、72、99 步用相同设置复测。仅在严格超过此前最高正确数时保存。每个新高生成一份约 222 GB 的 FP32 检查点，最多 4 份。主机还需为 CPU 主参数、梯度、优化器和 PLE 预留内存。训练结束时 `selected.json` 标出选定的步数。每个候选包含 `model/` 下的 PyTorch 分布式检查点和 8 份 CPU PLE，供相同模型结构重载评分。没有保存优化器状态，也未生成 vLLM 发布文件。

### 反向对照

保留相同的输入顺序、预热、前向和权重入口，单独切换两次反向矩阵乘。下面两次运行都开启固定顺序输入梯度累加，使同一个 token 的多份梯度按原专家槽位在 FP32 中依次相加。它是可选的重复性诊断，默认命令保留原训练的累加方式。比较 loss 时按相同步号配对，首步在任何梯度更新之前计算。

```bash
torchrun --standalone --nproc-per-node=8 "$recipe/train.py" --mode mxfp8 \
  --ordered-input-grad --weights "$BF16" --data "$TOKENS" --export "$RUN/mx8-ordered"
torchrun --standalone --nproc-per-node=8 "$recipe/train.py" --mode mxfp8 \
  --ordered-input-grad --bf16-backward --weights "$BF16" --data "$TOKENS" --export "$RUN/bf16-backward"
```

每组的 `training.json` 包含各步学习率、全局交叉熵、rank 0 原生调用计数、全程均值和最后 10 步的均值。即使开发集没有超过底座，完成全部更新后仍保留该文件。可以直接核对两组的 loss 差值。

```bash
python3 - "$RUN" <<'PY'
import json
import sys
from pathlib import Path

mx, bf = [json.loads((Path(sys.argv[1]) / arm / "training.json").read_bytes())
          for arm in ("mx8-ordered", "bf16-backward")]
assert mx["ordered_input_grad"] and bf["ordered_input_grad"]
assert not mx["bf16_backward"] and bf["bf16_backward"]
assert all(mx[key] == bf[key] for key in ("revision", "train_sha256", "world"))
assert [(s["step"], s["lr"]) for s in mx["steps"]] == [(s["step"], s["lr"]) for s in bf["steps"]]
for key in ("mean_loss", "last10_loss"):
    print(key, "MXFP8", mx[key], "BF16", bf[key], "delta", mx[key] - bf[key])
PY
```

### 重载与配对评分

选型完成后再打开独立题单。每个任务先用未训练权重评分，再重载选中的 FP32 检查点，使用相同的原生 MXFP8 前向。两个数据集分别使用独立输出目录。每秩保留逐题回答，`summary.json` 汇总答对数、变化题数和百分点差值。SemEval 使用与开发集相同的自由生成，无法解析计错。

```bash
torchrun --standalone --nproc-per-node=8 "$recipe/score_mxfp8.py" --task semeval \
  --weights "$BF16" --checkpoint "$RUN/mxfp8" --packet "$TOKENS/logic-test.jsonl" \
  --output "$RUN/paired-semeval"
```

MMLU-Pro 采用[固定版本的公开 test 划分](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)。设置 `MMLU_TEST` 指向对应的 Parquet 文件。准备脚本需要 PyArrow 和 tiktoken，会校验源文件及 12,032 题的 token 文件。零样本提示以 `Answer:` 结束，只比较题面合法选项的单 token 分数，每卡输入预算 2,304 token。这一口径不测长思考生成。

```bash
python3 "$recipe/prepare_mmlu.py" --source "$MMLU_TEST" --model "$FP8_SOURCE" \
  --output "$TOKENS/mmlu-direct.jsonl"
torchrun --standalone --nproc-per-node=8 "$recipe/score_mxfp8.py" --task mmlu \
  --weights "$BF16" --checkpoint "$RUN/mxfp8" --packet "$TOKENS/mmlu-direct.jsonl" \
  --output "$RUN/paired-mmlu"
```

## 运行与导出

以下为 MXFP4 与 VQ4 的导出步骤。设置 `BF16` 指向准备好的 BF16 权重，`VQ4_PTQ` 指向 VQ4-PTQ 包，`RUN` 指向本次运行的独立目录。两条路线的命令可以分别运行。各条路线的训练输出和打包输出需要使用新目录。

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
