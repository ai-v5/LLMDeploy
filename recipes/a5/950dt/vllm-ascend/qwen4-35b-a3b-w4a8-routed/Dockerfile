FROM quay.io/ascend/vllm-ascend@sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11

COPY recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/prepare_runtime.py recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/patch-files.json recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/runtime.patch recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/serve.sh /opt/llmdeploy-qwen4/
COPY recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-fp8/prepare_runtime.py recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/patch-files.json recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/runtime.patch /opt/llmdeploy-qwen4/routed/
RUN python /opt/llmdeploy-qwen4/prepare_runtime.py && \
    python /opt/llmdeploy-qwen4/routed/prepare_runtime.py

COPY recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/recipe.json recipes/a5/950dt/vllm-ascend/qwen4-35b-a3b-w4a8-routed/entrypoint.sh /opt/llmdeploy-qwen4/
ENTRYPOINT ["/bin/bash", "/opt/llmdeploy-qwen4/entrypoint.sh"]
