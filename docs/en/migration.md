# Host migration and client configuration

## Verify the destination

- Check Linux aarch64, eight available and healthy 950DT cards under one OS, and resource ownership.
- Confirm the driver, device nodes, and CANN. The reference versions are driver `26.2.0.b021` and CANN `9.2.0`.
- Verify the pinned revision's 83 files, the image ID, and the required patches. Provide disk space for weights, temporary data, images, and caches.
- Verify host RAM and 256 GiB of container shared memory for Engram CPU offload and DP sharing. Check device KV memory separately.
- Fill out the private host configuration with disjoint model, runtime, and artifact paths, and use the target's own topology and RDMA/UBURMA settings.

## Connect a client

Use the service's loopback listener through an SSH forward.

```sh
ssh -N -L 19001:127.0.0.1:8900 USER@HOST
```

The example API base is `http://127.0.0.1:19001/v1`. For shared access, use the [authenticated gateway](gateway.md). DSH provider type is `openai-completions`. Keep credentials in the existing local client configuration.

```json
{
  "id": "ds-v4.1-flash-1017",
  "contextWindow": 1048576,
  "maxTokens": 32768,
  "input": ["text", "image"]
}
```

The 1,048,576-token combined context allows 1,015,808 input tokens when reserving 32,768 output tokens. Before advertising a shared 1M window, verify each backend.

### DeepInfer DSH context budgeting

The [client patch](../../client-patches/deepinfer-budget/) targets the pinned DSH `0.2.1-rc.2` source. It counts serialized requests with the matching tokenizer and deepseek-recipe 0.2.0, including templates and tools. It reserves an additional 16,384 tokens for headroom, uses a conservative image budget, and fails closed when counting fails. Both provider variants use 32,768 output tokens and one compaction recovery. Use the patch's installation and verification instructions before activating it in a real profile.

## Functional checks and rollback

1. Verify `/health` and `/v1/models` and confirm that the expected workers initialized. Use `scripts/smoke.py` to test text, SSE completion, and cache usage with synthetic prompts.
2. Check text, images, tools, and cache reads in the intended client. Repeat prefixes on the same DP rank for cache checks.
3. Verify long inputs and output boundaries separately. The prior 512K instance covered up to 640 images, and the 1M deployment ran a 16-image regression. Check request-body limits separately from the model context.
4. Check `/metrics` and all eight DP workers. Keep the previous instance and configuration until the new route is verified. If using [idle recovery](recovery.md), pause it during maintenance and rebind to the accepted instance before enabling it again.
