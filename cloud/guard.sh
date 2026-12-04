#!/usr/bin/env bash
# Stop every VM of the group once the group's GPU-hours reach a limit:
#   cloud/guard.sh <hours>             checks every five minutes; leave it running while any job runs
#   cloud/guard.sh <hours> --dry-run   one check; prints what it would stop and stops nothing
set -uo pipefail
cd "$(dirname "$0")"
LIMIT="$1"; DRY="${2:-}"
while true; do
  TOTAL="$(./status.sh --total 2>/dev/null || echo "")"
  if [ -n "$TOTAL" ] && python3 -c "import sys; sys.exit(0 if float('$TOTAL') >= float('$LIMIT') else 1)"; then
    echo "group total $TOTAL >= $LIMIT GPU-hours: stopping the group"
    if [ "$DRY" = "--dry-run" ]; then
      echo "dry run, these VMs would be stopped:"
      gcloud compute instances list --filter="labels.group=galaxy-vlm AND status!=TERMINATED" --format="value(name,zone.basename(),status)"
    else
      ./stop.sh stop --all
    fi
    exit 0
  fi
  [ "$DRY" = "--dry-run" ] && { echo "group total $TOTAL < $LIMIT GPU-hours: nothing to do"; exit 0; }
  sleep 300
done
