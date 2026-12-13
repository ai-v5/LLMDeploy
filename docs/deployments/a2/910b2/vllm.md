# DeepSeek-V4.1-Flash-1017 · A2 单机八卡

在一台 A2 上运行 1017 W4A8 文本推理。采用社区 vLLM Ascend 启动器，单实例使用 8 张 910B2。已有八卡加载、短文本对话和流式 API 的验收记录。

| 项目 | 部署配置 |
| --- | --- |
| 硬件 | A2，8 × Ascend 910B2，每卡 64 GiB HBM，[华为硬件兼容性查询](https://info.support.huawei.com/computing/tools/compatibility-query/enterprise/ascend-computing/system-compatibility?lang=en) |
| 软件 | Linux arm64，vLLM 0.27.1，容器 CANN 9.1.0。历史验收使用驱动 25.5.1 |
| 并行 | TP8 / DP1 / EP8，启用前缀缓存，DSpark K=5 |
| 模型 | [1017 W4A8 Ascend 权重](https://www.modelscope.cn/models/chiro2001/DeepSeek-V4.1-Flash-1017-w4a8-Ascend) · [原版模型 MIT 许可](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/LICENSE) |

## 准备权重与 Engram

在拥有部署权限的空闲主机上检查 8 张卡、主机内存和模型存储空间。Engram 表会使用主机内存。将示例模型路径换为本机专用目录，按发布方的清单校验固定 revision，再重组两个 Engram 表。

```sh
export MODEL=/srv/models/DeepSeek-V4.1-Flash-1017-W4A8
modelscope download --model chiro2001/DeepSeek-V4.1-Flash-1017-w4a8-Ascend \
  --revision 18291cb3607cef10558c202d6ad8edd62288bab0 --local_dir "$MODEL"

(
  cd "$MODEL"
  printf '%s  %s\n' ee14fb935c8082b3f1cd93a7d465816d13ca821bfd22531635065b17fd21c19a SHA256SUMS | sha256sum -c -
  sha256sum --check --strict SHA256SUMS
  bash engram_int8/reassemble_engram_weights.sh
)
```

## 从公开材料构建镜像

使用[社区源码](https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B/tree/889a6a92797d94ee2c7f6fc59a89bc9a7156b261)和固定的 ARM64 基础镜像。量化快照附带的 DSpark 修复会在写入前校验原文件。见[版本与校验记录](../../../../recipes/a2/910b2/vllm-ascend/deepseek-v4.1-flash-1017-w4a8/recipe.json)中的完整镜像摘要和修复前后 SHA256。

```sh
git clone https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B.git dsv41-a2-runtime
cd dsv41-a2-runtime
git checkout --detach 889a6a92797d94ee2c7f6fc59a89bc9a7156b261
bash "$MODEL/release/runtime/apply_runtime_fix.sh" "$PWD"

base=quay.nju.edu.cn/ascend/vllm-ascend@sha256:0713ca300d55cd907a8beb9fca2444d8f2cf18036e9652f73a636d3dc54fc2a4
docker pull --platform linux/arm64 "$base"
BASE_IMAGE="$base" IMAGE_TAG=dsv41-1017-a2:v9 SKIP_PGO=1 bash scripts/build_image.sh
```

`dsv41-1017-a2:v9` 是示例的本地构建标签。重建产物需要重新验收。本仓仅提供构建入口，上游组件按各自条款使用。

## 启动本机监听

审阅上游启动器的设备挂载、权限和网络参数，确认示例端口空闲。启动器以具备 NPU 访问权限的容器运行，并使用 host 网络。下面显式绑定回环地址，关闭宿主机缓存清理，保留当前批量和图模式设置。

```sh
name=dsv41-a2-example
if docker container inspect "$name" >/dev/null 2>&1; then
  printf '%s\n' "Container name is already in use" >&2
  exit 1
fi

MODEL="$MODEL" IMAGE=dsv41-1017-a2:v9 NAME="$name" PATCH_MODE=baked \
  HOST=127.0.0.1 PORT=8000 SERVED_NAME=deepseek-v41-flash-1017-w4a8 \
  DEVS='0 1 2 3 4 5 6 7' TP=8 DP=1 MAX_LEN=1048576 \
  MAX_SEQS=16 BAT_TOKENS=8192 GPU_UTIL=0.90 PREFIX=1 \
  ENGRAM=1 ENGRAM_DEVICE_INDEX=0 SPEC=1 SP_TOKENS=5 GRAPH=1 DRAFT_GRAPH=1 \
  CAPTURE_SIZES=1,2,3,4,6,12,18,24,30,36,42,48,60,72,96 \
  V41_KV32_REPACK=0 PYTHON_PGO=0 DROPCACHE=0 SKCACHE_GC=0 \
  KV_ARGS_EXTRA=--enable-prompt-tokens-details \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 READY_TIMEOUT=3600 bash scripts/serve_a2.sh
```

## 验收

先确认 8 张卡各有一名推理 worker，并检查容器启动日志。模型列表应包含 `deepseek-v41-flash-1017-w4a8`，流式请求应返回正文并以 `[DONE]` 结束。

```sh
endpoint=http://127.0.0.1:8000
curl -fsS "$endpoint/health"
curl -fsS "$endpoint/v1/models"
curl -fsSN "$endpoint/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v41-flash-1017-w4a8","messages":[{"role":"user","content":"Answer with only the result of 17 + 25."}],"max_tokens":32,"stream":true}'
```

历史验收覆盖八卡加载、模型列表以及普通和流式短文本对话。上下文上限 `1048576` 是启动配置。完整窗口、视觉请求和生产容量需要单独验证。[vLLM Ascend 的 A2 指南](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)给出了双机部署，适用于不同的配置。
