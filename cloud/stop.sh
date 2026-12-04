#!/usr/bin/env bash
# Stop or delete group VMs:  cloud/stop.sh stop|delete <job>... | --all
# The GPU-hour ledger is brought up to date before anything is deleted.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
ACTION="$1"; shift
if [ "${1:-}" = "--all" ]; then
  mapfile -t NAMES < <(gcloud compute instances list --filter="labels.group=galaxy-vlm" --format="value(name)")
else
  NAMES=(); for J in "$@"; do NAMES+=("$(vm_name "$J")"); done
fi
mkdir -p ../runs
for NAME in "${NAMES[@]}"; do
  ZONE="$(group_zone "$NAME")"
  if [ -z "$ZONE" ]; then echo "skip $NAME: not a VM of this group" >&2; continue; fi
  case "$ACTION" in
    stop) gcloud compute instances stop "$NAME" --zone "$ZONE" --quiet ;;
    delete)
      gcloud compute instances stop "$NAME" --zone "$ZONE" --quiet || true
      ./status.sh --total > /dev/null
      gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet
      for F in ../runs/first_vm/*; do   # a deleted VM is nobody's first VM any more
        if [ -f "$F" ] && [ "galaxy-$(head -n1 "$F")" = "$NAME" ]; then rm -f "$F"; fi
      done ;;
    *) echo "unknown action $ACTION" >&2; exit 2 ;;
  esac
done
