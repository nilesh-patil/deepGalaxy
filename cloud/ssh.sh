#!/usr/bin/env bash
# Run a command on a group VM:  cloud/ssh.sh <job> '<command>'
# Every call also refreshes the VM's heartbeat.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
NAME="$(vm_name "$1")"; shift
ZONE="$(group_zone "$NAME" 2> /dev/null || true)"
if [ -z "$ZONE" ]; then
  # When the cloud API does not answer (an expired sign-in, say), reach the VM by its name on the internal network,
  # but only if it carried the group label the last time the API answered (runs/group_vms_last_seen.txt).
  if ! gcloud auth print-access-token > /dev/null 2>&1 && grep -q -x -- "$NAME" ../runs/group_vms_last_seen.txt 2> /dev/null; then
    exec ssh -i ~/.ssh/google_compute_engine -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no \
      -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$NAME" \
      "touch /var/run/galaxy/heartbeat; $*"
  fi
  echo "$NAME is not a VM of this group" >&2; exit 1
fi
exec gcloud compute ssh "$NAME" --zone "$ZONE" --internal-ip --quiet \
  --command "touch /var/run/galaxy/heartbeat; $*" -- -o ServerAliveInterval=30
