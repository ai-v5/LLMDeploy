# MiniMax-H3 Ref2VA 部署与验证

Ref2VA 根据参考素材和文字提示生成带声音的视频。本次用一张参考图验证了从请求上传、模型生成到 MP4 解码的完整流程。

## 准备权重

使用 `MiniMaxAI/MiniMax-H3` 的 Ref2VA 权重，固定 revision 为 `12253298adb81e36757eabebb81d2ba1c0cc70cc`。下载时保留模型索引、文本编码器、生成模型以及音视频编解码器之间的相对结构。按该 revision 的文件清单核对大小和哈希，再将模型位置赋给 `H3_MODEL`。[MiniMax 官方权重与模型说明](https://huggingface.co/MiniMaxAI/MiniMax-H3)

## 启动服务

服务使用 vLLM 0.32.0 和 vLLM-Omni。下面的命令展示本次验证采用的并行方式和权重卸载选项。`H3_PARALLEL_SIZE` 应与分配给服务的设备数一致，监听地址和端口由部署者设置。

```sh
vllm serve "$H3_MODEL" --omni --task-type ref2va \
  --host "$H3_LISTEN_ADDRESS" --port "$H3_PORT" \
  --num-gpus "$H3_PARALLEL_SIZE" --usp "$H3_PARALLEL_SIZE" --ring 1 \
  --text-encoder-tp-size "$H3_PARALLEL_SIZE" \
  --vae-parallel-mode tile --vae-use-tiling \
  --vae-patch-parallel-size "$H3_PARALLEL_SIZE" \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --diffusion-attention-backend FLASH_ATTN --trust-remote-code
```

`--dlo-no-use-allgather` 配合逐层卸载，使各进程从主机内存读取所需权重。更换运行环境时，应核对主机内存容量、注意力后端和通信支持，并重新执行生成验证。[vLLM-Omni 的 MiniMax-H3 部署指南](https://github.com/vllm-project/vllm-omni/blob/v0.32.0/recipes/MiniMaxAI/MiniMax-H3.md)

## 用参考图生成视频

将服务地址赋给 `H3_BASE_URL`，将一张 PNG 参考图和待写入的 MP4 文件名分别赋给 `H3_REFERENCE`、`H3_OUTPUT`。同步视频接口接收 multipart 表单，成功时返回可直接保存的 MP4 字节。

```sh
curl --fail --show-error --silent "$H3_BASE_URL/v1/videos/sync" \
  --form "input_reference=@${H3_REFERENCE};type=image/png" \
  --form-string 'prompt=参考图中的纸船向右缓缓漂动，水面泛起涟漪，伴有流水声。' \
  --form-string 'width=1344' --form-string 'height=768' \
  --form-string 'aspect_ratio=adaptive' --form-string 'short_edge=768' \
  --form-string 'fps=24' --form-string 'num_inference_steps=50' \
  --form-string 'flow_shift=12.0' --form-string 'seed=3100' \
  --form-string 'extra_params={"task":"ref2va","duration":5.0,"audio_flow_shift":3.0}' \
  --output "$H3_OUTPUT"
```

## 验收

在模型服务的原生入口通过 `GET /v1/models` 确认模型已注册，再提交带参考图的生成请求。验收样片包含 1344 × 768 的 H.264 视频和 32 kHz 双声道 AAC 音频，两个轨道均通过完整解码。可用以下命令检查自己的输出。

```sh
ffprobe -v error -show_streams -show_format -of json "$H3_OUTPUT"
ffmpeg -v error -xerror -i "$H3_OUTPUT" -map 0:v:0 -map 0:a:0 -f null -
```
