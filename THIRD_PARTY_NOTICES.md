# Third-party notices

LLMDeploy original scripts, documentation, and original modifications are licensed under **AGPL-3.0-only**, as provided in the root `LICENSE`. This does not replace the licenses or copyright notices applicable to upstream code portions.

The following unified diffs retain portions of upstream **Apache License 2.0** source code:

| Patch | Upstream source | Pinned commit |
| --- | --- | --- |
| `patches/model-runner-eager-fallback.patch` | [vLLM](https://github.com/vllm-project/vllm), `vllm/v1/worker/gpu/model_runner.py` | `db9527a46873454610df6dbedf79a36d6bf1a7f6` |
| `patches/decoder-prefill-no-trimming.patch` | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend), `vllm_ascend/models/deepseek_v41/decoder_replay_layers.py` | `f978348e9045fb045a4281d189339ef2ca1f1a45` |
| `recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch` | [vLLM](https://github.com/vllm-project/vllm) and vLLM Ascend, including changes from [#24591](https://github.com/vllm-project/vllm-ascend/pull/24591) and [#24674](https://github.com/vllm-project/vllm-ascend/pull/24674) | Base image and individual sources pinned in [the deployment recipe](recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/recipe.json) and [manifest](recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/patch-files.json) |
| `recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/runtime.patch` | [vLLM Ascend](https://github.com/vllm-project/vllm-ascend), `vllm_ascend/quantization/configs/fp8_config.py` | Base image and source SHA-256 pinned in [the deployment recipe](recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/recipe.json) and [manifest](recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/patch-files.json) |
| `patches/deepinfer/a2-910b-modelslim-w8a8.patch` | [DeepInfer Ascend fork](https://github.com/ai-v5/deepinfer_ascend), 910B ModelSlim baseline | `07e5002c08bce137ab2a86a5a1fc8bb652729ad6` |
| `patches/deepinfer/a2-910b-ep16-resident.patch` | DeepInfer Ascend fork, EP16 resident-expert baseline | `07e5002c08bce137ab2a86a5a1fc8bb652729ad6` |
| `patches/deepinfer/a2-910b-w4a8-source.patch` | DeepInfer Ascend fork, W4A8 source changes on the two-patch baseline | `07e5002c08bce137ab2a86a5a1fc8bb652729ad6` |

The vLLM-derived changes retain applicable upstream SPDX copyright notices. Existing upstream copyright, SPDX, license and attribution notices remain in the source files when these patches are applied. The root project license does not remove those requirements. The Apache-2.0 license text is reproduced in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).

LLMDeploy does not distribute the vLLM repositories, CANN, drivers, DSL binary dependencies, container images or model weights. Those dependencies remain subject to their respective upstream licenses and terms; this repository's license does not grant rights to those separate products.

The DeepInfer recipe references the [DeepInfer Ascend fork](https://github.com/ai-v5/deepinfer_ascend) (Apache-2.0) and [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) (MIT). Source preparation reads pinned public Git objects and preserves the DeepInfer license in the generated, ignored build context. Complete repositories, vendor dependencies and built binaries are not vendored here; the listed 910B diffs include upstream source context. Preserve each upstream license and copyright notice when obtaining or redistributing them; the root AGPL license does not replace those licenses.

The SemEval data preparation, training configuration, and evaluation scripts in [the Qwen4 text LoRA recipe](training/qwen4-35b-a3b-text-lora/README.md) retain their original Apache-2.0 SPDX notices. See [the Apache-2.0 license text](licenses/Apache-2.0.txt).
