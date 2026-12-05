# Hy4-flash on Ascend 950DT

This historical record describes a BF16 Hy4-flash deployment on one eight-card Ascend 950DT host. All eight ranks completed graph capture and the service passed synthetic text generation. Recreating the deployment requires recovering the corresponding runtime image, source, and weight revision.

## Startup configuration

| Setting | Historical configuration |
| --- | --- |
| Devices and host architecture | Ascend 950DT, eight cards on one arm64 host |
| Runtime | CANN 9.3.0 and vLLM `0.34.1.dev0+g62d4bc3c7` |
| Model and parallelism | BF16, TP=8, DP=1, expert parallelism enabled |
| Scheduling and decoding | `max_model_len=524288`, `max_num_seqs=2`, standard decoding |
| Graph capture | `cudagraph_mode=PIECEWISE`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1` |
| Attention | `vllm_ascend.attention.mla_v1.AscendMLABackend` |

The launcher set `HY4_PREFILL_SINK=1`, `HY4_ATTN_OP_SPLIT=1`, `HY4_ALLOW_ENGRAM=1`, `HY4_ASCEND_MLA=1`, `HY4_ASCEND_MLA_STRICT=1`, and `HY4_GPU_MEMORY_UTILIZATION=0.95`. The historical runtime image had the local image config ID `sha256:a142c5e748ee0ae64dd423efc41cfea5723026a285075ba027ca58c57af6470a`. To retrieve the image, obtain a pullable repository digest or a checksum-verifiable image archive.

## Weights and native runtime files

Tencent's public [`tencent/Hy4-flash` BF16 snapshot](https://huggingface.co/tencent/Hy4-flash/tree/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e) is a candidate for a new deployment. Its weight index lists 148 shards and `440520833910` bytes in `metadata.total_size`. The historical index also listed 148 shards, with a total size of `440521065214` bytes. The historical model revision remains unidentified. Verify the deployment independently if you use the public snapshot.

The runtime adaptation used the two files below. The SHA-256 values are for the original file bytes, including their original line endings.

| File | SHA-256 |
| --- | --- |
| `flash_ascend.py` | `3eb37037f6dc93b56edaa4159daf10a3afa4575da27ae7d3c0a05073928a6f8c` |
| `ascend_indexer.py` | `d9f28c7dcb1837a8d4b3b664f1478a95b961449c669cb586b7c37b0feed83aee` |

Use the two files together and confirm their source baseline and license. The runtime can fall back to a dense causal indexer stub if the native indexer fails to initialize, and the service may still start. Confirm the active indexer before evaluating long contexts. On the dense path, attention work grows quadratically with sequence length.

## Verification on a new deployment

1. Pin the target weight revision, runtime image, and native runtime files, then verify each artifact.
2. Start with standard decoding. Confirm that all eight ranks are ready, `PIECEWISE` graph capture completes, and the expected attention and indexer paths are active.
3. Send regular and SSE synthetic text requests and check their generated text and final status. Test the context length for your workload with room for output tokens. The historical `524288` value was the configured limit, and the historical checks covered startup and synthetic generation.
