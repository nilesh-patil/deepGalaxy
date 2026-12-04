#!/usr/bin/env bash
# Copy the working tree's code (not runs/, not .git) to ~/galaxy on a group VM:  cloud/push.sh <job>
set -euo pipefail
cd "$(dirname "$0")/.."
tar czf - --exclude='__pycache__' vlm baseline search cloud cnn encoders transformer extra *.py pixi.toml pixi.lock |
  ./cloud/ssh.sh "$1" "mkdir -p ~/galaxy/runs && tar xzf - -C ~/galaxy"
