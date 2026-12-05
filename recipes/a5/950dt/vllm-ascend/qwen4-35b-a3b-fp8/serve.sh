#!/usr/bin/env bash
set -eo pipefail

for setup in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
    if [[ -r "$setup" ]]; then
        source "$setup"
        break
    fi
done
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/atb/set_env.sh
fi

exec python - "$@" <<'PY'
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu

if torch.npu.device_count() != 1:
    raise RuntimeError('This recipe requires exactly one container-visible NPU')

recipe = json.loads(Path('/opt/llmdeploy-qwen4/recipe.json').read_text(encoding='utf-8'))
port = str(int(os.environ.get('PORT', '8000')))
argv = ['vllm', 'serve', '/model', '--host', '127.0.0.1', '--port', port,
        '--served-model-name', recipe['model']['served_name'], *recipe['vllm_args']]
os.execvp(argv[0], argv)
PY
