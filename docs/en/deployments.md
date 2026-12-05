# Deployment catalog

Choose a deployment by model, inference engine, and hardware. The guides describe what was verified and link to pinned recipes where available.

| Hardware | Engine or topology | Guides |
| --- | --- | --- |
| A5 / 950DT | vLLM Ascend | [Single-node 8 cards](vllm.md) or [single-node 5 cards](vllm-five-card.md) |
| A5 / 950DT | vLLM Ascend · Qwen4-35B-A3B official FP8 | [Single-card 1M text serving](vllm-qwen4-fp8.md) |
| A5 / 950DT | vLLM Ascend · Hy4-flash BF16 | [Historical eight-card deployment](vllm-hy4-flash.md) |
| A5 / 950DT | DeepInfer single-node 8-card P/D | [Native deployment](deepinfer-topologies.md), [historical API](deepinfer.md), [replica pool](deepinfer-pool.md) |
| A5 / 950DT | DeepInfer two-node 8P + 8D | [Disaggregated P/D](deepinfer-topologies.md#single-node-and-pd-api). Limited native inference passed, with online API verification pending. |
| A5 / 950DT | DeepInfer two-node 16-card EP16 | [EP16](deepinfer-topologies.md#ep16-launch). Limited native inference passed, with a distributed API launcher pending. |
| A2 and A3 | Verification pending | Start with the [new hardware template](new-platform.md). |

For reference-image video generation with audio, see [MiniMax-H3 Ref2VA](minimax-h3.md). For host changes, follow the [migration checklist](migration.md).
