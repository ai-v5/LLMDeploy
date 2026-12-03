# Deployment provenance

This historical record covers the fixed vLLM Ascend deployment through October 20, 2026. See the [structured deployment record](../../records/950dt8-1017.json) for dependencies and artifact identity.

- The deployment used pinned DeepSeek-V4.1-Flash-1017 weights and exact image and source identities. CANN 9.2.0 was mounted read-only. The runtime added the DSL 0.7.1 tooling, three native operators, and metadata modules.
- One Linux OS exposed eight cards with TP1 / DP8 / EP8. The fixed V2 runner used `FULL_DECODE_ONLY` graphs with capture sizes 1, 2, and 4. The fallback patch preserves the intended eager path. Disabling optional decoder prefill trimming resolved the recorded retrieval test while preserving prefix caching and SWA bounded replay.
- The context window moved to 1,048,576 tokens, with 32,768 requested output tokens and four concurrent requests per DP configured. Engram used shared host memory. Historical acceptance of image limits differs between the earlier 512K instance and the 1M instance. See [migration and client checks](migration.md).
- The primary and secondary each passed near-window retrieval with five targeted content checks, real multi-turn history and caching, and checks across eight DP ranks. The cutover drained requests and retained the prior instances for rollback.

Revalidate when changing the host, image, CANN installation, model revision, or patch set.
