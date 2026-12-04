#!/usr/bin/env bash
# Runs ON a job VM: the locked pixi environments named as arguments (vlm, jax) and the dataset.
# Safe to run twice.   bash galaxy/cloud/setup_pixi.sh vlm
set -euo pipefail
touch /var/run/galaxy/heartbeat
if [ ! -x "$HOME/.pixi/bin/pixi" ]; then curl -fsSL https://pixi.sh/install.sh | PIXI_NO_PATH_UPDATE=1 sh; fi
PIXI="$HOME/.pixi/bin/pixi"
cd "$HOME/galaxy"
mkdir -p runs
# a VM that ran earlier work in the earlier pinned environment keeps that package list
if [ -s runs/pip_freeze.txt ] && ! grep -q "^# pixi" runs/pip_freeze.txt; then cp runs/pip_freeze.txt runs/pip_freeze_pre_pixi.txt; fi
: > runs/pip_freeze.txt
for ENV in "$@"; do
  (while true; do touch /var/run/galaxy/heartbeat; sleep 30; done) > /dev/null 2>&1 & BEAT=$!
  "$PIXI" install --frozen -e "$ENV"
  kill $BEAT
  echo "# pixi environment $ENV, pixi.lock sha256 $(sha256sum pixi.lock | cut -d' ' -f1)" >> runs/pip_freeze.txt
  "$PIXI" list --frozen -e "$ENV" >> runs/pip_freeze.txt
done
"$PIXI" run --frozen -e "$1" fetch-data
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > runs/gpu.txt
touch /var/run/galaxy/heartbeat
