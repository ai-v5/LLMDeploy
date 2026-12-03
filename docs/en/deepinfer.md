# Ascend 950DT DeepInfer API deployment

This historical profile runs native DeepInfer on a single eight-card host with a separate deepseek-recipe HTTP environment. For newer native builds, including the 1202 record and the two-node options, see [deployment topologies](deepinfer-topologies.md).

## Pinned configuration

The [historical recipe](../../recipes/a5/950dt/deepinfer/deepseek-v4.1-flash-1017/recipe.json) pins Python source, native extension, model, and image. The separate `source_build_candidate` describes a newer build.

| Component | Historical profile |
| --- | --- |
| Host | Linux aarch64, A5 / 950DT, DP8 / EP8 / CP1, up to four requests per rank |
| Model | DeepSeek-V4.1-Flash-1017 revision `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Source | [DeepInfer Ascend](https://github.com/ai-v5/deepinfer_ascend) at `07e5002c08bce137ab2a86a5a1fc8bb652729ad6` |
| Software | CANN 9.2.0, Python 3.12.13, GCC 13.4.0, torch 2.13.0+cpu, torch-npu 2.13.0rc1 |
| API | deepseek-recipe 0.2.0, Chat Completions, Responses, and Messages over JSON or SSE |
| Limits | Combined 1,048,576-token window, up to 32,768 output tokens, up to 999 images subject to the same token budget |
| Scheduling | Prefill budget 2048, interval 64, EPLB interval 8192, memory fraction 0.95 |
| Speculative decode | NEXTN up to five, graph interval six, and adaptive DSpark disabled |

## Prepare the host

Confirm authorization, device health and idle cards, driver and CANN versions, RDMA devices, and host memory, shared memory, and storage. Verify all weights and start with the public host example.

```sh
python3 scripts/verify_model.py --root /srv/models/DeepSeek-V4.1-Flash-1017 --full
mkdir -p local
cp hosts/a5/950dt/deepinfer.example.json local/deepinfer-host.json
```

Set paths, container name, ports, and imported image ID in the private host file. Mount weights read-only and keep writable artifacts and caches on persistent storage. Point `warmup_file` to a synthetic workload you prepared.

## Obtain the runtime

The historical image is supplied by the operator. Verify its source tar SHA and image ID before using it. The [serving overlay](../../images/deepinfer/Dockerfile) expects the pinned native/API parent. The preparation tool reads pinned public Git objects, and the overlay verifies the parent's native hash.

```sh
git clone --no-checkout https://github.com/ai-v5/deepinfer_ascend.git local/deepinfer-source
python3 scripts/prepare_deepinfer_image.py --source local/deepinfer-source --output local/deepinfer-build
docker build --network none --iidfile local/deepinfer-image.id local/deepinfer-build
```

For a fresh candidate use the [source Dockerfile](../../images/deepinfer/Dockerfile.source), which starts from the public CANN 9.2.0 beta.2 image and builds GCC, native dependencies, and separate native and API environments.

```sh
docker build --platform linux/arm64 \
  --file images/deepinfer/Dockerfile.source \
  --build-arg MAX_JOBS=8 \
  --tag deepinfer-ascend:source-candidate .
```

Use a Linux aarch64 builder with Docker BuildKit and public dependency access. Adjust `MAX_JOBS` for available RAM. The Dockerfile still needs image-build and hardware acceptance. Pin and verify artifacts together, then check kernels, collectives, model behavior, and API behavior before creating a new recipe.

## Render, launch, and verify

Start with the [synthetic warmup example](../../recipes/a5/950dt/deepinfer/deepseek-v4.1-flash-1017/warmup.example.json) and add samples for your target input shapes. Render and review the generated script, then launch after confirming availability.

```sh
python3 scripts/render_deepinfer.py --host local/deepinfer-host.json --output local/run-deepinfer.sh
bash -n local/run-deepinfer.sh
less local/run-deepinfer.sh
# Run after reviewing the script and confirming resource ownership.
bash local/run-deepinfer.sh
```

The script checks device health, occupancy, target paths, image, and available ports before Docker launch. The container uses `restart=no` and the native API listens on loopback.

```sh
curl --fail http://127.0.0.1:8900/health
curl --fail http://127.0.0.1:8900/v1/models
python3 scripts/smoke_deepinfer.py --base http://127.0.0.1:8900/v1
```

Verify JSON, SSE, reasoning, tools, images, independent streams, cancellation and subsequent requests, and real client use. Check retrieval, actual usage, and rejection before SSE for over-limit requests. Route external traffic through the [authenticated replica pool](deepinfer-pool.md). Drain connections before changes and configure [idle recovery](recovery.md) against the exact accepted instance.
