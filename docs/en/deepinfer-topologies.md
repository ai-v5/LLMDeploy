# DeepInfer deployment topologies

The native deployment runs DeepSeek-V4.1-Flash-1017 in three configurations on Ascend 950DT. Each configuration ran a limited native inference workload. An online API, full-window workloads, and additional input types require separate verification.

## 1202 Single-node deployment

On December 2, 2026, DeepInfer was rebuilt on Linux aarch64 with eight Ascend 950DT cards. Native offline text prefill and decode passed with DP8 / EP8 / CP1 / ENP8 and fixed MTP5.

| Component | Pinned version or configuration |
| --- | --- |
| DeepInfer | [Upstream commit `70081482`](https://github.com/deepseek-ai/DeepInfer/commit/700814822b63fd04b73146b7deb346380cd90351), with submodules pinned by that commit |
| Weights | DeepSeek-V4.1-Flash-1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`. See the [weight manifest](../../recipes/deepseek-v4.1-flash-1017/model-files.json). |
| Build | CANN 9.3, GCC 13.4, Python 3.12, PyTorch 2.13.0+cpu, torch-npu 2.13.0, Triton 3.7.1 |

1. Stage the Engram checkpoint loading copy on the CPU. DeepEP writes it to the NPU with a host-to-device copy, and the runtime table stays on the NPU. See the [host staging patch](https://github.com/ai-v5/deepinfer_ascend/blob/b1203ac1bcc57df099d6e336255bf6a7b6e9bb83/patches/ascend/deepep-engram-host-staging.patch) for the approach and rebuild against the pinned 1202 submodules.
2. Check `aclnnGemmSyrkGetWorkspaceSize` against the installed CANN headers. The 1202 environment required `cubeMathType=0` for BF16. Match headers, startup objects, and library paths to GCC 13 where Bisheng and JIT require it. Verify DeepEP, DeepGEMM, and TileLang with shared-library flags `-shared` and `--shared`.
3. Follow the [upstream build instructions](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#build-from-source). Verify eight-card communication, Engram allocation, model load, and synthetic text prefill and decode. Recheck communication and JIT after driver, firmware, or toolchain changes.

The 1202 build has pending verification for online API, two-node P/D, and EP16. The topology guidance below refers to the separate pinned source tree in the topology record.

## Compare the topologies

| Topology | Resources | Layout | Role |
| --- | --- | --- | --- |
| Single-node 8P8D | One node, 8 cards | DP8 / EP8 / CP1, ranks 0–7 | All eight cards participate in both prefill and decode |
| Two-node 8P + 8D | Two nodes, 16 cards | Independent DP8 / EP8 / CP1 engines, each with ranks 0–7 | Prefill and decode exchange text prefix checkpoints |
| Two-node EP16 | Two nodes, 16 cards | One DP16 / EP16 / CP1 engine, with ranks 0–7 and 8–15 on the respective nodes | All sixteen cards participate in both stages |

Confirm both nodes share a physical 64-card pod and validate cross-node collectives. For independent eight-card replicas, use the [replica pool guide](deepinfer-pool.md).

## Pinned source and runtime

The [topology record](../../recipes/a5/950dt/deepinfer/deepseek-v4.1-flash-1017/native-topologies.json) records the public fork commit `b1203ac1bcc57df099d6e336255bf6a7b6e9bb83`, native build commit `7429712e0bd31418bba121bc9b152058579e1894`, and their identical tree `42a07a920e56cf35bb9704fa2818c8f57222f14b`. It also pins the image, native extension, model, and driver artifacts. The historical renderer uses a different recipe.

Match Python source, native extension, weights, dependencies, and drivers on each node. Source and native code were mounted separately from the historical image. Record fresh artifact hashes and repeat verification if you rebuild. For the source-build status, see [DeepInfer API deployment](deepinfer.md).

## Mounts and engine settings

Verify shared weights on each node using the model manifest. Mount them read-only at `/model`, source and native code read-only at `/runtime`, and per-instance writable artifacts at `/artifacts`. Keep the checkpoint directory separate and accessible only to trusted workers. Key persistent DeepJIT and TileLang caches by source, compiler, device, and dependency identity.

```sh
python3 scripts/verify_model.py --root /srv/models/DeepSeek-V4.1-Flash-1017 --full
```

Use the `NORMAL` KV layout, CP1, DP equal to EP, and five MTP draft tokens. `--no-dspark` disables adaptive DSpark verification while fixed MTP stays enabled.

| Setting | Value |
| --- | --- |
| `max_model_len` / `max_output_tokens` | `1048576` / `32768`. The first is the configured combined input/output window. |
| `max_num_batched_tokens` | `2048` |
| `prefill_any_interval` | `1` |
| `eplb_interval` / `eplb_after_prefill` | `8192` / `False` |
| `DEEPINFER_USE_NEXTN_DECODE` | `5` |
| `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` | `6` |

Size sequence admission and memory utilization per deployment. Include weights, state slots, graphs, workspace, and actual KV capacity in the calculation.

## Single-node and P/D API

The pinned `examples/serve_recipe.py` starts a local DP8 / EP8 worker pool. Run a single HTTP worker for the pool. The following is a template for online API verification on a new host.

```sh
export DEEPINFER_ACCELERATOR=ascend
export PYTHONPATH=/runtime:/runtime/examples
export DEEPINFER_USE_NEXTN_DECODE=5
export DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=6
export DJ_JIT_CACHE_DIR=/artifacts/compiled-cache
export TILELANG_CACHE_DIR=/artifacts/tilelang-cache
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29500

/opt/deepinfer-api-venv/bin/python /runtime/examples/serve_recipe.py \
  --model /model --worker-python /opt/deepinfer-venv/bin/python \
  --model-revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --max-model-len 1048576 --max-output-tokens 32768 \
  --max-num-batched-tokens 2048 --max-num-seqs 4 \
  --gpu-memory-utilization 0.95 \
  --prefill-any-interval 1 --eplb-interval 8192 --no-dspark \
  --warmup-workload /config/warmup.json --host 127.0.0.1 --port 8900
```

For two-node P/D, give the prefill process `--pd-role prefill --pd-checkpoint-dir /shared/checkpoints`. Give decode `--pd-role decode --pd-checkpoint-dir /shared/checkpoints --pd-prefill-url "$PREFILL_ROOT_URL"`. The workers use separate local rendezvous groups. Set the prefill listener to an address reachable by decode and pass the same `DEEPINFER_PD_API_KEY` through each side's process environment. Place the public decode listener behind an [authenticated gateway](deepinfer-pool.md).

The prefill worker exports the last complete cache block. Decode verifies model and layout identity, token fingerprints, and file integrity before restoring and computing the remaining suffix. This text-only path uses CPU serialization and trusted shared storage. Multimodal requests and structured output transfer still need separate implementations or verification.

## EP16 launch

Use a single DP16 / EP16 engine split across the nodes. A controller starts eight global ranks on each node and coordinates readiness, requests, cancellation, errors, and shutdown. Workers use global `RANK`, `WORLD_SIZE=16`, and a common rendezvous address on node 0.

The local API CLI launches all configured workers on the current node. For a short offline check, use the [pinned launcher](https://github.com/ai-v5/deepinfer_ascend/blob/b1203ac1bcc57df099d6e336255bf6a7b6e9bb83/examples/_launch.py) with `offline_inference.py --ep 16 --dp 16 --cp 1`. In the launcher environment, `WORLD_SIZE=2` and `RANK=0/1` identify the two nodes. A distributed online API launcher is pending.

## Verify before serving

Confirm device health and ownership, versions, and all-rank collectives. Load the model and warm up expected request shapes. Check token counts, MTP sampling, all-rank participation, checkpoint restoration, and equivalence with local full decode where applicable. Verify JSON and SSE, authentication, cancellation and subsequent requests, cache reuse, context boundaries, worker failure, and process exit before admitting traffic. See [idle recovery](recovery.md) and [notifications](notifications.md) for shared hosts.
