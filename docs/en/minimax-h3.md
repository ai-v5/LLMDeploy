# MiniMax-H3 Ref2VA deployment and verification

Ref2VA uses reference media and a text prompt to generate a video with audio. Verification covered uploading one reference image, generating the video, and decoding both tracks of the returned MP4.

## Prepare the weights

Use Ref2VA weights from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) at revision `12253298adb81e36757eabebb81d2ba1c0cc70cc`. Preserve the relative structure of the index, text encoder, generation model, and audio and video codecs. Verify sizes and hashes against the file list, and set `H3_MODEL` to the model directory.

## Start the service

Use vLLM 0.32.0 with vLLM-Omni. Set `H3_PARALLEL_SIZE` to the number of allocated devices, and set the listen address and port.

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

With distributed layer-wise offload, `--dlo-no-use-allgather` has each process read the weights it needs from host memory. On a new environment, verify host memory, the attention backend, and collective support. See the [vLLM-Omni recipe](https://github.com/vllm-project/vllm-omni/blob/v0.32.0/recipes/MiniMaxAI/MiniMax-H3.md).

## Generate a video from a reference image

Set `H3_BASE_URL`, `H3_REFERENCE` to a PNG file, and `H3_OUTPUT` to the destination MP4. The synchronous endpoint accepts multipart form data and returns MP4 bytes.

```sh
curl --fail --show-error --silent "$H3_BASE_URL/v1/videos/sync" \
  --form "input_reference=@${H3_REFERENCE};type=image/png" \
  --form-string 'prompt=The paper boat in the reference image drifts slowly to the right, with ripples and the sound of flowing water.' \
  --form-string 'width=1344' --form-string 'height=768' \
  --form-string 'aspect_ratio=adaptive' --form-string 'short_edge=768' \
  --form-string 'fps=24' --form-string 'num_inference_steps=50' \
  --form-string 'flow_shift=12.0' --form-string 'seed=3100' \
  --form-string 'extra_params={"task":"ref2va","duration":5.0,"audio_flow_shift":3.0}' \
  --output "$H3_OUTPUT"
```

## Verify the result

Use `GET /v1/models` to check registration at the native service, then submit a reference-image request. The verified sample decoded completely and contained 1344 × 768 H.264 video and 32 kHz stereo AAC audio. Inspect and decode both tracks in your output.

```sh
ffprobe -v error -show_streams -show_format -of json "$H3_OUTPUT"
ffmpeg -v error -xerror -i "$H3_OUTPUT" -map 0:v:0 -map 0:a:0 -f null -
```
