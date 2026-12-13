# Qwen4-35B-A3B 训练配方

这些配方适用于昇腾 950DT 上的纯文本训练。配方固定官方 FP8 权重版本、SemEval-2026 Task 11 输入和助手回答损失掩码。用 160 条开发样本选择检查点，独立测试使用 191 条官方测试题。

## FP8 LoRA

冻结底座，只更新注意力投影上的 LoRA。官方 FP8 底座按对应尺度反量化，用 BF16 训练前反向。导出时以 FP32 合并 LoRA 增量，回写对应的 BF16 投影，其余原生 FP8 权重与尺度保持原格式。

[环境、训练、续训与原生 FP8 导出](../../training/qwen4-35b-a3b-text-lora/README.md)

## MXFP8 SFT

在路由专家的 gate_up 和 down 投影上，用原生 MXFP8 矩阵乘计算前向、输入梯度和权重梯度。全参更新使用 FP32 主权重。可以固定前向，只切换到 BF16 反向做对照。开发集选定的检查点可用于 SemEval 和 MMLU-Pro 配对评测。

[训练、BF16 反向对照和重载评分](../../training/qwen4-35b-a3b-quantized-sft/README.md#原生-mxfp8)

## MXFP4 SFT

单机 8 卡 FSDP2 全参训练。路由专家的正向使用原生 MXFP8 激活和 MXFP4 权重，反向使用 BF16。配方使用 792 条训练样本，训练 99 步，预热 8 步，峰值学习率 `3e-6`。

[训练命令与 MXFP4 打包导出](../../training/qwen4-35b-a3b-quantized-sft/README.md#运行与导出)

## VQ4 SFT

从同格式 VQ4 量化底座出发。专家采用共享四维码本、每 32 个权重一组以及 3-bit 尺度差编码，按同格式导出为平均 2.356 bit/专家权重。配方使用同一训练序列的前 512 条训练 64 步。预热 8 步后，非专家、W2 专家和其余专家的学习率分别为 `3e-6`、`2e-4`、`2e-5`。

[训练命令与 VQ4 打包导出](../../training/qwen4-35b-a3b-quantized-sft/README.md#运行与导出)
