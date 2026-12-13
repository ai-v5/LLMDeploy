# DeepSeek-V4.1-Flash-1017 on eight A2 cards

Serve the 1017 W4A8 checkpoint on one A2 node. The community vLLM Ascend launcher places one instance across eight 910B2 cards. A prior run verified model loading, short text completions, and streaming.

| Component | Deployment configuration |
| --- | --- |
| Hardware | A2, 8 × Ascend 910B2, 64 GiB HBM per card. See [Huawei compatibility lookup](https://info.support.huawei.com/computing/tools/compatibility-query/enterprise/ascend-computing/system-compatibility?lang=en). |
| Software | Linux arm64, vLLM 0.27.1, CANN 9.1.0 inside the container. The prior run used driver 25.5.1. |
| Parallelism | TP8 / DP1 / EP8, prefix caching, DSpark K=5 |
| Model | [1017 W4A8 Ascend checkpoint](https://www.modelscope.cn/models/chiro2001/DeepSeek-V4.1-Flash-1017-w4a8-Ascend) · [MIT license for the original model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/LICENSE) |

## Prepare the checkpoint and Engram tables

On an idle host where you have deployment permission, check the eight cards, host memory, and model storage. Engram tables use host memory. Use a dedicated model directory, verify the publisher's manifest at the pinned revision, and reassemble the two Engram tables.

```sh
export MODEL=/srv/models/DeepSeek-V4.1-Flash-1017-W4A8
modelscope download --model chiro2001/DeepSeek-V4.1-Flash-1017-w4a8-Ascend \
  --revision 18291cb3607cef10558c202d6ad8edd62288bab0 --local_dir "$MODEL"

(
  cd "$MODEL"
  printf '%s  %s\n' ee14fb935c8082b3f1cd93a7d465816d13ca821bfd22531635065b17fd21c19a SHA256SUMS | sha256sum -c -
  sha256sum --check --strict SHA256SUMS
  bash engram_int8/reassemble_engram_weights.sh
)
```

## Build the image from public inputs

Use the [community source](https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B/tree/889a6a92797d94ee2c7f6fc59a89bc9a7156b261) and the pinned Arm64 base image. The checkpoint's runtime fix checks the original DSpark file before writing the replacement. The [version and checksum record](../../recipes/a2/910b2/vllm-ascend/deepseek-v4.1-flash-1017-w4a8/recipe.json) lists the image digest and both patch checksums.

```sh
git clone https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B.git dsv41-a2-runtime
cd dsv41-a2-runtime
git checkout --detach 889a6a92797d94ee2c7f6fc59a89bc9a7156b261
bash "$MODEL/release/runtime/apply_runtime_fix.sh" "$PWD"

base=quay.nju.edu.cn/ascend/vllm-ascend@sha256:0713ca300d55cd907a8beb9fca2444d8f2cf18036e9652f73a636d3dc54fc2a4
docker pull --platform linux/arm64 "$base"
BASE_IMAGE="$base" IMAGE_TAG=dsv41-1017-a2:v9 SKIP_PGO=1 bash scripts/build_image.sh
```

`dsv41-1017-a2:v9` is the example's local build tag. Revalidate the image you build. The upstream components retain their respective terms.

## Start the loopback listener

Review the launcher's device mounts, privileges, and network settings. Make sure the example port is free. The launcher runs a container with NPU access and host networking. This invocation binds the API to loopback, disables host cache clearing, and retains the tested batch and graph settings.

```sh
name=dsv41-a2-example
if docker container inspect "$name" >/dev/null 2>&1; then
  printf '%s\n' "Container name is already in use" >&2
  exit 1
fi

MODEL="$MODEL" IMAGE=dsv41-1017-a2:v9 NAME="$name" PATCH_MODE=baked \
  HOST=127.0.0.1 PORT=8000 SERVED_NAME=deepseek-v41-flash-1017-w4a8 \
  DEVS='0 1 2 3 4 5 6 7' TP=8 DP=1 MAX_LEN=1048576 \
  MAX_SEQS=16 BAT_TOKENS=8192 GPU_UTIL=0.90 PREFIX=1 \
  ENGRAM=1 ENGRAM_DEVICE_INDEX=0 SPEC=1 SP_TOKENS=5 GRAPH=1 DRAFT_GRAPH=1 \
  CAPTURE_SIZES=1,2,3,4,6,12,18,24,30,36,42,48,60,72,96 \
  V41_KV32_REPACK=0 PYTHON_PGO=0 DROPCACHE=0 SKCACHE_GC=0 \
  KV_ARGS_EXTRA=--enable-prompt-tokens-details \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 READY_TIMEOUT=3600 bash scripts/serve_a2.sh
```

## Verify the service

Check for an inference worker on each card and review the container's startup log. The model list should include `deepseek-v41-flash-1017-w4a8`. The streaming request should return text and terminate with `[DONE]`.

```sh
endpoint=http://127.0.0.1:8000
curl -fsS "$endpoint/health"
curl -fsS "$endpoint/v1/models"
curl -fsSN "$endpoint/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v41-flash-1017-w4a8","messages":[{"role":"user","content":"Answer with only the result of 17 + 25."}],"max_tokens":32,"stream":true}'
```

The prior run covered eight-card loading, model discovery, and short text requests with and without streaming. The configured context limit is `1048576`. Verify full-window requests, vision, and production capacity separately. The [upstream vLLM Ascend A2 guide](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html) documents a two-node configuration.
