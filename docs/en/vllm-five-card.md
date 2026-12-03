# Ascend 950DT single-node, five-card vLLM Ascend

This DeepSeek-V4.1-Flash-1017 recipe combines TP1, DP5, EP5, and DSpark speculative generation in one OpenAI-compatible service.

## Pinned versions and preparation

| Component | Configuration |
| --- | --- |
| Host | Linux aarch64 with five Ascend 950DT cards |
| Model | DeepSeek-V4.1-Flash-1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, served as `ds-v4.1-flash-1017` |
| Runtime | CANN 9.2.0. See [image and build inputs](image-build.md) and the [fixed recipe](../../recipes/deepseek-v4.1-flash-1017/recipe.json). |
| Shared memory | 256 GiB, with Engram CPU offload and DP shared memory |
| Expert mapping | [EP5 patch](../../patches/vllm-ep5-expert-map.patch) and its [pinned hash manifest](../../patches/manifest-ep5.json) |

```sh
python3 scripts/verify_model.py --root /srv/models/DeepSeek-V4.1-Flash-1017 --full
```

Use a dedicated container and mount the model at `/model`, the repository read-only at `/deployment`, and a writable directory at `/runtime`. Mount the target CANN installation, driver libraries, and five selected devices. Set `ASCEND_RT_VISIBLE_DEVICES` to those devices. The [eight-card renderer](../../scripts/render.py) is a reference for mounts and targets eight cards.

## Patch and launch

The five-card mapping gives the 384 target experts 385 slots and the 128 draft experts 130 slots. Actual expert indices stay the same.

In the writable container, set the CANN environment and apply the five-card profile, which verifies and applies the base and EP5 patches.

```sh
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.2.0
export ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME"
export ASCEND_OPP_PATH="$ASCEND_TOOLKIT_HOME/opp"
export VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export CANNBOTDSL_CACHE_DIR=/runtime/cannbot-dsl-0.7.1-cann920
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:/usr/local/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common
source "$ASCEND_TOOLKIT_HOME/set_env.sh"
python3 /deployment/scripts/apply_patches.py --profile five-card
```

Adjust CANN paths for the target environment, then launch.

```sh
vllm serve /model --host 127.0.0.1 --port 8900 \
  --served-model-name ds-v4.1-flash-1017 \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --tensor-parallel-size 1 --data-parallel-size 5 --data-parallel-size-local 5 \
  --enable-expert-parallel --quantization deepseek_v4_fp8 \
  --max-model-len 1048576 --max-num-batched-tokens 2048 --max-num-seqs 4 \
  --block-size 128 --enable-prefix-caching --swa-bounded-replay \
  --limit-mm-per-prompt '{"image":640}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":16}' \
  --safetensors-load-strategy lazy \
  --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":true,"multistream_overlap_shared_expert":true,"combine_quant_mode":4}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,18,24]}' \
  --enable-prompt-tokens-details \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}'
```

## Verification

Short text generation, streaming, and basic requests on each of the five DP workers passed in the recorded environment. Verify `/health`, `/v1/models`, and client workloads in the new environment. The configured 1,048,576-token window, image limits, long output, and concurrent workloads require separate validation.
