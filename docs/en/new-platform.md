# New hardware deployment template

Choose a status such as planned, pending verification, or historically deployed. Record the specific hardware and verification completed.

| Field | Include |
| --- | --- |
| Hardware | Generation, model, cards per node, OS, and architecture |
| Engine and model | Upstream source, commit or tag, model revision, and recipe location |
| Software | Driver, CANN, Python, framework, compiler, submodules, and before/after patch hashes |
| Capacity | Configured context, output and image limits, parallelism, and scheduler settings |
| Artifacts | Image digest or local image ID, build inputs, and native and Python source identities |

## Deployment

List device ownership and health checks, weight verification, build or image import, private host configuration, reviewed command generation, explicit start, warmup, and authenticated access. Use the actual target device inventory and topology.

## Verification

Record local tests, CPU protocol fixtures, image build, NPU model workloads, and client acceptance as separate outcomes. Identify checks still pending after new software, hardware, or artifact changes.

## Operation and publishing

Link the applicable [gateway](gateway.md), [recovery](recovery.md), and [migration](migration.md) instructions. Describe readiness, cache behavior, drain, and rollback. Publish only redacted recipes, version pins, patches, and documentation. Use example addresses and device paths.
