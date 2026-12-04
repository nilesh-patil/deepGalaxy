#!/usr/bin/env bash
# Runs ON a job VM: Python environment and dataset. Safe to run twice.
set -euo pipefail
touch /var/run/galaxy/heartbeat
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
[ -d "$HOME/env" ] || uv venv --python 3.12 "$HOME/env"
VIRTUAL_ENV="$HOME/env" uv pip install -q -r "$HOME/galaxy/cloud/requirements.txt"
"$HOME/env/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
import sys
sys.path.insert(0, "galaxy")
from vlm.data import REPO_ID, REVISION
print(snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=["data/*"]))
PY
"$HOME/env/bin/python" -m pip --version >/dev/null 2>&1 || true
VIRTUAL_ENV="$HOME/env" uv pip freeze > "$HOME/galaxy/runs/pip_freeze.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$HOME/galaxy/runs/gpu.txt"
touch /var/run/galaxy/heartbeat
