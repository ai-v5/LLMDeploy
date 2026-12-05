# Qwen4-35B-A3B official FP8 on one Ascend 950DT

Serve the official FP8 checkpoint with TP1, DP1, one sequence, MTP3, and `FULL_DECODE_ONLY` graphs. Verification covered on-device FP8 PLE lookup, non-streaming and streaming Chat Completions, and `1,048,575` input tokens plus `1` output token. Input, including the chat template, and output share a `1,048,576`-token window. Multimodal, concurrent, and multi-card deployments still need verification.

## Pin the model and runtime

| Component | Verified version |
| --- | --- |
| [Official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | `4d35041fcd017a5608bd83bb65388757919d029c` |
| `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5` ARM64 image manifest | `sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11` |
| Inference runtime | vLLM `0.34.0+empty`, vLLM Ascend `0.34.0rc1`, CANN `9.3.0.P257`, torch-npu `2.10.0.post7`, Triton Ascend `3.6.0.post2` |
| Observed host driver | `25.6.rc2`. Repeat verification with a different driver or image. |

Run the following from the repository root on an ARM64 host. The service loads tokenizer code from the pinned snapshot and runs offline. Full verification reads all 55 files, including every weight shard.

```bash
recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8
export MODEL_DIR=/srv/models/Qwen4-35B-A3B-FP8
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir "$MODEL_DIR"
python3 scripts/verify_model.py --root "$MODEL_DIR" \
  --manifest "$recipe/model-files.json" --full

base=quay.io/ascend/vllm-ascend@sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11
docker pull --platform linux/arm64 "$base"
test "$(docker image inspect --format '{{.Id}}' "$base")" = \
  sha256:271d905bf78e47dcc75affbb742b5b504d163709620ed52981b53e3972839e6e
docker build --platform linux/arm64 -t llmdeploy-qwen4-fp8:950dt "$recipe"
```

The build checks the patch hash and the before and after hashes of nine source files. Patched files use LF. Native block FP8 uses BF16 activations. `cpu_offload=false` keeps the FP8 Engram/PLE weights on the device. [Pinned settings](../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/recipe.json) · [Runtime patch](../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch) · [Patch manifest](../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/patch-files.json)

## Start a single-card service

Use `npu-smi info` to find a healthy, idle card and confirm its device nodes and driver mounts. Set the physical card with `NPU_ID` and the loopback listening port with `PORT`. The example maps one physical card to logical device `0` inside the container.

```bash
export NPU_ID=0 PORT=8000
set -euo pipefail
devices=()
for node in "/dev/davinci${NPU_ID}" /dev/davinci_manager /dev/hisi_hdc; do
  test -c "$node"
  devices+=(--device "$node")
done
for directory in /dev/ummu /dev/uburma; do
  test -d "$directory"
  while IFS= read -r node; do devices+=(--device "$node"); done \
    < <(find "$directory" -maxdepth 2 -type c -print)
done
mkdir -p "$PWD/local/qwen4-torch-extensions"
docker run -d --name qwen4-fp8 --restart=no --network host --shm-size 8g \
  "${devices[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PORT \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e TORCH_EXTENSIONS_DIR=/qwen4-ext \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "$MODEL_DIR:/model:ro" \
  -v "$PWD/local/qwen4-torch-extensions:/qwen4-ext" \
  llmdeploy-qwen4-fp8:950dt
```

FP8 loading was verified under Docker. The full-window test used an OCI container with the same base image and patch. The commands above package those inputs as a derived image. Run the verification below on the target host. Wait for `/health` to succeed after first-start compilation and graph capture.

## Verify and roll back

```bash
base_url="http://127.0.0.1:$PORT"
curl -fsS "$base_url/health"
curl -fsS "$base_url/v1/models"
curl -fsS "$base_url/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-fp8","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":24}'
```

- Check that the model catalog includes `qwen4-35b-a3b-fp8` with `max_model_len=1048576`. The completion should return `42`. Repeat with `"stream":true` and `curl -N`. The text deltas should form `42`, followed by `[DONE]`.
- For a boundary check, send an array of `1,048,575` valid token IDs from the pinned tokenizer to `/v1/completions` with `max_tokens=1`. Confirm `usage.prompt_tokens` and `usage.completion_tokens`. For chat, count the prompt after applying the chat template and reserve output tokens inside the window.
- To expose the loopback service, route the model ID through an [authenticated gateway](gateway.md) and repeat both API checks through the gateway. To roll back, remove the model route and run `docker stop qwen4-fp8`.

## Upstream compatibility

The pinned stack uses the Ascend registration, config bridge, and MTP CPU length sync work from #24674, and the tokenizer, renderer, parser and Engram compatibility work from #24591. The core Qwen4 MoE changes have landed in vLLM main. [Ascend #24674](https://github.com/vllm-project/vllm-ascend/pull/24674) · [Ascend #24591](https://github.com/vllm-project/vllm-ascend/pull/24591) · [vLLM #71659](https://github.com/vllm-project/vllm/pull/71659)

On the verified CANN stack, `aclnnEmbedding` rejects the E4M3 PLE table. The patch gathers the original `uint8` bit patterns on the NPU, decodes them through an exact 256-entry E4M3 table, and keeps the existing BF16 conversion and scaling. Device output matched the CPU reference element by element. This fallback is a candidate for the Ascend backend with regression tests for lookup and model loading. Use the community tutorial for its W4A8/MXFP checkpoint and quantization settings. [Ascend #24680](https://github.com/vllm-project/vllm-ascend/pull/24680)
