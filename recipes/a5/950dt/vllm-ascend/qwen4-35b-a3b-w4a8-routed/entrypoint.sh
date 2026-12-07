#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import hashlib
import json
from pathlib import Path

recipe = json.loads(Path('/opt/llmdeploy-qwen4/recipe.json').read_bytes())
index = Path('/model/model.safetensors.index.json')
if not index.is_file() or hashlib.sha256(index.read_bytes()).hexdigest() != recipe['model']['index_sha256']:
    raise SystemExit('Mount the routed W4A8 checkpoint with the index pinned in recipe.json at /model')
PY

export QWEN4_ROUTED_MXFP4=1
exec /bin/bash /opt/llmdeploy-qwen4/serve.sh
