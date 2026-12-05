FROM quay.io/ascend/vllm-ascend@sha256:8daf572a9862165f7bc8b0978098bf8bbd0138b4dad57cf81fee872d0d8bdc11

COPY prepare_runtime.py patch-files.json runtime.patch recipe.json serve.sh /opt/llmdeploy-qwen4/
RUN python /opt/llmdeploy-qwen4/prepare_runtime.py

ENTRYPOINT ["/bin/bash", "/opt/llmdeploy-qwen4/serve.sh"]
