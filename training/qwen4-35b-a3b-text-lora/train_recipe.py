# SPDX-License-Identifier: Apache-2.0
"""Use the TorchTitan-Ascend Qwen4 recipe with fixed SemEval settings."""

import os


def qwen4_semeval_lora():
    from torchtitan_ascend_recipes.models.qwen4 import qwen4_fp8_source_lora_sft

    config = qwen4_fp8_source_lora_sft()
    config.debug.seed = 20261206
    steps = int(os.environ["QWEN4_STOP_STEP"])
    if steps not in (24, 60, 99):
        raise ValueError("QWEN4_STOP_STEP must be 24, 60, or 99")
    config.training.steps = steps
    config.optim.optimizer.optimizers[0].lr = 3e-5
    return config
