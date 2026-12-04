#!/usr/bin/env bash
# Forward a local port to a port on a group VM (blocks until killed):
#   cloud/tunnel.sh <job> <local-port> <remote-port>
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
NAME="$(vm_name "$1")"
ZONE="$(group_zone "$NAME")"
[ -n "$ZONE" ] || { echo "$NAME is not a VM of this group" >&2; exit 1; }
exec gcloud compute ssh "$NAME" --zone "$ZONE" --internal-ip --quiet -- \
  -N -L "$2:127.0.0.1:$3" -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes
