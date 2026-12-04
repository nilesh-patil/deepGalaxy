#!/usr/bin/env bash
# Stop and start a group VM:  cloud/restart.sh <job>
# A VM is stopped by the platform once it has run for its maximum duration; the clock starts again
# at every start, so a restart between two stages gives a long job a fresh allowance. Nothing may
# be running on the VM. Exits 1 if the VM could not be started again (no GPU capacity).
set -uo pipefail
cd "$(dirname "$0")"
source ./common.sh
NAME="$(vm_name "$1")"
ZONE="$(group_zone "$NAME")"
[ -n "$ZONE" ] || { echo "$NAME is not a VM of this group" >&2; exit 2; }
gcloud compute instances stop "$NAME" --zone "$ZONE" --quiet || exit 1
./status.sh --total > /dev/null
gcloud compute instances start "$NAME" --zone "$ZONE" --quiet || exit 1
echo "restarted $NAME in $ZONE"
