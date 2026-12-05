# vLLM Ascend images and operator builds

## Transfer a verified runtime

The fixed runtime image ID is `sha256:f9bb675777595e2b3783c4b1cc6e683e4e9db2c39cc562d2be93d1b5e21cccdd`. Export it on the source host, carry the verified tar and SHA-256 file to the target, then verify before importing.

```sh
docker save local/dsv41flash1017:ops071-cann920-r1 -o runtime-image.tar
sha256sum runtime-image.tar > runtime-image.tar.sha256
# Transfer both files to the target host.
sha256sum -c runtime-image.tar.sha256
docker load -i runtime-image.tar
docker image inspect local/dsv41flash1017:ops071-cann920-r1 --format '{{.Id}}'
```

Verify the imported image ID. The image contains DSL tooling and native operators. Mount the host CANN installation read-only and apply the repository's vLLM patches at launch.

## Pinned patches for DeepSeek 1017

These two patches apply to the vLLM and vLLM Ascend source versions pinned by the [DeepSeek 1017 recipe](../../recipes/deepseek-v4.1-flash-1017/recipe.json). The [patch manifest](../../patches/manifest.json) records SHA-256 hashes for the patches and for each source file before and after patching.

| Patch | Scope |
| --- | --- |
| `model-runner-eager-fallback.patch` | Skips the compiled path when the scheduler selects `CUDAGraphMode.NONE` and the model declares `requires_uncompiled_fallback`. |
| `decoder-prefill-no-trimming.patch` | Disables optional decoder prefill trimming in this version. Native configuration governs prefix caching and SWA. |

The [patch script](../../scripts/apply_patches.py) edits source files in the writable container layer. It verifies hashes and runs `git apply --check` before writing, skips files that already match the patched hash, and verifies the result after applying each patch.

When upgrading the image or upstream commit, the recipe maintainer checks for an upstream fix and verifies the eager path, cold-request retrieval, caching, image inputs, and tool calls on the target version. Retire the corresponding patch and update the recipe once those checks pass.

Original changes use AGPL-3.0-only. Upstream code retained in the patches uses Apache-2.0. Applying the patches preserves the upstream files' license and copyright notices. [Third-party notices](../../THIRD_PARTY_NOTICES.md)

## Rebuild the operators

The [recipe](../../recipes/deepseek-v4.1-flash-1017/recipe.json) pins the base platform manifest and image ID. A tar checksum identifies a separate artifact.

```sh
docker pull --platform linux/arm64 quay.io/ascend/vllm-ascend@sha256:6663aec974511e6a63d1c6510503537ed83cd524c6866050b6001fc89aa386c6
docker image inspect quay.io/ascend/vllm-ascend@sha256:6663aec974511e6a63d1c6510503537ed83cd524c6866050b6001fc89aa386c6 --format '{{.Id}}'
```

Use the locked [dependency manifest](../../build/dependencies.json) for the aarch64 Python 3.12 wheel, CANNBot DSL source, and hashes. Prefer the checked raw archive. If necessary, fetch the matching [official source](https://gitcode.com/cann/cannbot-dsl) at commit `4025ade4a1000053fe38bba192d70ce5fdba835b`; the builder uses `git archive` for that commit. Install the full CANN 9.2.0 toolkit on the build host.

Use a fresh build directory. The following build container is CPU-only and runs without network access.

```sh
mkdir -p local/build
docker run --name llmdeploy-ops-build --network none --cpus 16 --memory 32g \
  -v "$PWD:/deployment:ro" -v "$PWD/downloads:/deps:ro" \
  -v "$PWD/local/build:/build" \
  -v /usr/local/Ascend/cann-9.2.0:/usr/local/Ascend/cann-9.2.0:ro \
  -e ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.2.0 \
  -e HOME=/build/home -e OMP_NUM_THREADS=1 -e CARGO_BUILD_JOBS=16 -e MAX_JOBS=16 \
  --entrypoint /bin/bash \
  sha256:70c3a5e7087afbe99e4d625e429a65e47f3975b405eead2a247dac7be2625689 \
  --noprofile --norc /deployment/build/build_ops.sh
```

The builder targets `dav-3510`, builds `mqsmla`, `qli`, and `qsli`, and checks metadata imports. Require exit code 0 and `PASS_BUILD_AND_IMPORT_ONLY` before committing an image.

```sh
docker inspect llmdeploy-ops-build --format '{{.State.ExitCode}}'
docker commit llmdeploy-ops-build local/dsv41flash1017:rebuilt-ops071
docker image inspect local/dsv41flash1017:rebuilt-ops071 --format '{{.Id}}'
```

Record the resulting image ID in your host configuration and verify patches and full model behavior on the target.
