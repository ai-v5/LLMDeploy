# Qwen4-35B-A3B training recipes

These recipes cover text-only training on Ascend 950DT. They pin the official FP8 source revision and the SemEval-2026 Task 11 inputs, and apply loss only to assistant answers. Checkpoint selection uses 160 development examples. The held-out evaluation uses all 191 official test examples.

## FP8 LoRA

Freeze the base and train LoRA on attention projections. Decode the official FP8 base using its original scales and run training forward and backward in BF16. Export by computing the LoRA merge in FP32 and writing only the adapted BF16 projections while preserving the original native FP8 tensors and scales.

[Environment, training, resume, and native FP8 export](../../training/qwen4-35b-a3b-text-lora/README.md)

## MXFP8 SFT

Use native MXFP8 matrix multiplication for the forward pass, input gradients and weight gradients of the routed gate_up and down projections. Full-parameter updates keep FP32 master weights. A BF16 backward control keeps the same MXFP8 forward pass. Compare the base and the dev-selected checkpoint on SemEval and MMLU-Pro.

[Training, BF16 backward control and checkpoint evaluation](../../training/qwen4-35b-a3b-quantized-sft/README.md#原生-mxfp8)

## MXFP4 SFT

Run full-parameter FSDP2 on eight cards in one node. The routed experts use native MXFP8 activations and MXFP4 weights for the forward pass, and BF16 for backward. Train for 99 steps on 792 examples, with eight warmup steps and a peak learning rate of `3e-6`.

[Training commands and MXFP4 packed export](../../training/qwen4-35b-a3b-quantized-sft/README.md#运行与导出)

## VQ4 SFT

Start from the same-format VQ4 PTQ checkpoint. Routed experts use a shared four-dimensional codebook, 32-weight groups, and 3-bit scale deltas. The packed output averages 2.356 bits per routed-expert weight. The recipe takes the first 512 examples in the same training order and runs for 64 steps. After eight warmup steps, the rates are `3e-6` for non-experts, `2e-4` for W2 experts, and `2e-5` for the other experts.

[Training commands and VQ4 packed export](../../training/qwen4-35b-a3b-quantized-sft/README.md#运行与导出)
