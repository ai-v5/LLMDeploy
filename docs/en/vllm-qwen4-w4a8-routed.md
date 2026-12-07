# Deploy Qwen4-35B-A3B routed W4A8

This recipe loads routed MXFP4 expert weights with MXFP8 activations on one Ascend 950DT. The vLLM Ascend patch selects the `W4A8_MXFP` MoE scheme for the routed experts of layers 0–39. Shared experts, attention, PLE, and MTP follow the base model's loading paths. The checkpoint is derived from [Qwen4-35B-A3B official FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c).

## Build the image

Use an ARM64 host with the Ascend driver and Ascend Docker runtime installed. From the LLMDeploy checkout, build the two recipes at the pinned commit.

```bash
recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed
base_recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8
git archive 8bd1a103b097777727e89bce1de5034d7b90bb4a "$base_recipe" "$recipe" |
  docker build --platform linux/arm64 -f "$recipe/Dockerfile" -t llmdeploy-qwen4-w4a8:950dt -
```

The build applies the base FP8 patch and then the routed-expert patch. The build verifies the before and after SHA-256 hashes of the affected source files. [Patch and source hashes](../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/patch-files.json)

## Load the checkpoint

Set `MODEL_DIR` to the complete routed W4A8 snapshot, and use `npu-smi info` to select one idle 950DT. The example uses physical card `0` and serves on `127.0.0.1:8000`. The entry point checks the model index before it enables the routed-expert patch. [Runtime settings](../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/recipe.json)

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

## Verify generation

When the server is ready, check its startup log for `W4A8_MXFP routed expert selected` on 40 distinct model layers. The following request should return `42`.

```bash
curl -fsS "http://127.0.0.1:${PORT:-8000}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-w4a8-routed","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":24}'
```

Repeat the checks when changing the checkpoint, image, or patch.
