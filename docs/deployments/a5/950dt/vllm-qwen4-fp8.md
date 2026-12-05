# Qwen4-35B-A3B 官方 FP8 在 950DT 单卡部署

在一张 Ascend 950DT 上使用 `Qwen/Qwen4-35B-A3B-FP8` 启动文本服务。已验证设备端 FP8 PLE 查表、普通及流式 Chat Completions，以及 `1,048,575` 个输入 token 加 `1` 个输出 token。配方使用 TP1、DP1、单序列、MTP3 和 `FULL_DECODE_ONLY` 图模式。为正文预留的输出空间计入 `1,048,576` token 总窗口。多模态、并发和跨卡部署待验证。

## 准备权重与镜像

| 项目 | 固定版本 |
| --- | --- |
| [官方 FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c) | `4d35041fcd017a5608bd83bb65388757919d029c` |
| `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5` ARM64 镜像清单 | `sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11` |
| 容器运行时 | vLLM `0.34.0+empty`，vLLM Ascend `0.34.0rc1`，CANN `9.3.0.P257`，torch-npu `2.10.0.post7`，Triton Ascend `3.6.0.post2` |
| 实测主机驱动 | `25.6.rc2`，更换驱动或镜像后重新验收 |

从仓库根目录执行。模型配置使用快照内的 tokenizer 代码，服务以离线模式运行。`--full` 会读取全部权重并校验 55 个文件。

```bash
recipe=recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8
export MODEL_DIR=/srv/models/Qwen4-35B-A3B-FP8
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir "$MODEL_DIR"
python3 scripts/verify_model.py --root "$MODEL_DIR" \
  --manifest "$recipe/model-files.json" --full

base=quay.io/ascend/vllm-ascend@sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11
docker pull --platform linux/arm64 "$base"
test "$(docker image inspect --format '{{.Id}}' "$base")" = \
  sha256:271d905bf78e47dcc75affbb742b5b504d163709620ed52981b53e3972839e6e
docker build --platform linux/arm64 -t llmdeploy-qwen4-fp8:950dt "$recipe"
```

镜像构建会核对补丁及 9 个源文件的变更前后 SHA256，补丁输出统一为 LF。`fp8_mode=native` 使用分块 FP8 权重和 BF16 激活。`cpu_offload=false` 将 FP8 Engram/PLE 权重留在 NPU。[固定参数](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/recipe.json) · [源码补丁](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch) · [补丁校验清单](../../../../recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/patch-files.json)

## 绑定一张空闲卡

在 ARM64 主机上通过 `npu-smi info` 确认目标物理卡健康、空闲且有可用的设备节点。以下 `NPU_ID=0` 和 `PORT=8000` 为示例值。容器只挂载所选 `/dev/davinciN`，容器内逻辑卡号为 `0`。确认宿主已有相应驱动和设备访问权限。

```bash
export NPU_ID=0 PORT=8000
set -euo pipefail
devices=()
for node in "/dev/davinci${NPU_ID}" /dev/davinci_manager /dev/hisi_hdc; do
  test -c "$node"
  devices+=(--device "$node")
done
for directory in /dev/ummu /dev/uburma; do
  test -d "$directory"
  while IFS= read -r node; do devices+=(--device "$node"); done \
    < <(find "$directory" -maxdepth 2 -type c -print)
done
mkdir -p "$PWD/local/qwen4-torch-extensions"
docker run -d --name qwen4-fp8 --restart=no --network host --shm-size 8g \
  "${devices[@]}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e PORT \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e TORCH_EXTENSIONS_DIR=/qwen4-ext \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v "$MODEL_DIR:/model:ro" \
  -v "$PWD/local/qwen4-torch-extensions:/qwen4-ext" \
  llmdeploy-qwen4-fp8:950dt
```

实测时用 Docker 验证了 FP8 加载，完整 1M 验收使用同一基础镜像和补丁的 OCI 容器。这里给出等价的派生镜像部署步骤，换机时按下文验收。首次启动有编译与图捕获，等 `/health` 返回成功后再发请求。

## 验收与回退

```bash
base_url="http://127.0.0.1:$PORT"
curl -fsS "$base_url/health"
curl -fsS "$base_url/v1/models"
curl -fsS "$base_url/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-fp8","messages":[{"role":"user","content":"What is 17 + 25? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":24}'
```

- 模型目录应返回 `qwen4-35b-a3b-fp8` 和 `max_model_len=1048576`。普通请求应输出 `42`。使用同一请求加 `"stream":true` 和 `curl -N`，检查增量文本能拼成 `42` 并正常收到 `[DONE]`。
- 验证窗口上限时，用固定版本 tokenizer 生成 `1,048,575` 个合法 token ID，通过 `/v1/completions` 用整数数组提交，指定 `max_tokens=1`，核对响应的 `usage.prompt_tokens` 和 `usage.completion_tokens`。使用 Chat Completions 时，计算服务实际渲染后的模板 token，并从总窗口内扣除所需输出预算。
- 服务只绑定回环。对外提供时由[鉴权网关](../../../gateway.md)按模型 ID 转发，并通过网关复测普通和流式请求。回退时摘除该模型路由，停止本次启动的容器 `docker stop qwen4-fp8`，保留只读权重和原有服务。

## 上游兼容性

本配方复用了 vLLM Ascend 的模型注册、配置桥接及 MTP CPU 长度同步，以及 Qwen4 tokenizer、renderer、parser 与 Engram 的兼容工作。核心 Qwen4 MoE 支持已进入 vLLM 主分支。[Ascend #24674](https://github.com/vllm-project/vllm-ascend/pull/24674) · [Ascend #24591](https://github.com/vllm-project/vllm-ascend/pull/24591) · [vLLM #71659](https://github.com/vllm-project/vllm/pull/71659)

官方 FP8 还需要 950DT 的 E4M3 PLE 查表回退。实测的 CANN 路径无法对 E4M3 表直接执行 `aclnnEmbedding`。补丁在 NPU 上读取原权重的 `uint8` 位模式，用 256 项 E4M3 解码表还原值，再沿用原有 BF16 转换和缩放。设备端结果与 CPU 参考逐元素一致。改造上游时可将这部分独立为 Ascend 后端实现，并增加 E4M3 查表和在线加载回归。社区已有一份 W4A8/MXFP 部署说明，使用该版本时应采用对应权重与量化配置。[Ascend #24680](https://github.com/vllm-project/vllm-ascend/pull/24680)
