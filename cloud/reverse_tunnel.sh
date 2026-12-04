#!/usr/bin/env bash
# Make a port of this machine reachable from a group VM, on the VM's own loopback only (blocks until killed):
#   cloud/reverse_tunnel.sh <job> <vm-port> <local-port>
# The search over programs opens one to its proposer gate while a candidate's trial or optimisation step runs.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
NAME="$(vm_name "$1")"
ZONE="$(group_zone "$NAME")"
[ -n "$ZONE" ] || { echo "$NAME is not a VM of this group" >&2; exit 1; }
exec gcloud compute ssh "$NAME" --zone "$ZONE" --internal-ip --quiet -- \
  -N -R "127.0.0.1:$2:127.0.0.1:$3" -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes
