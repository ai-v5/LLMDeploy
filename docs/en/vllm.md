# Ascend 950DT eight-card vLLM Ascend

This DeepSeek-V4.1-Flash-1017 recipe was used on Linux aarch64 with eight 950DT cards. Consult the pinned recipe and deployment record when reproducing the deployment.

| Task | Source |
| --- | --- |
| Verify model, software, topology, and configured capacity | [Fixed recipe](../../recipes/deepseek-v4.1-flash-1017/recipe.json) |
| Verify weights | [Weight manifest](../../recipes/deepseek-v4.1-flash-1017/model-files.json) |
| Fill in a private host configuration | [Eight-card host example](../../hosts/950dt8.example.json) |
| Migrate or build the image | [Image build guide](image-build.md) |
| Render a command and verify readiness | [Migration guide](migration.md) |
| Check evidence for the recorded deployment | [Deployment provenance](deployment-record.md) and [structured record](../../records/950dt8-1017.json) |

A separate [five-card recipe](vllm-five-card.md) uses an EP5 expert mapping patch.
