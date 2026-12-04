#!/usr/bin/env bash
# List the group's VMs with GPU-hours counted from each VM's start time.
#   cloud/status.sh            table
#   cloud/status.sh --total    the group total only
#   cloud/status.sh --uptime <job>   hours since that job's VM was last started
set -euo pipefail
cd "$(dirname "$0")"
if [ "${1:-}" = "--uptime" ]; then
  source ./common.sh
  START="$(gcloud compute instances list --filter="name=('$(vm_name "$2")') AND labels.group=galaxy-vlm AND status=RUNNING" \
    --format="value(lastStartTimestamp)" | head -n1)"
  python3 -c "import datetime as d, sys; s = sys.argv[1]; print(f'{(d.datetime.now(d.timezone.utc) - d.datetime.fromisoformat(s)).total_seconds() / 3600:.2f}' if s else '0.00')" "$START"
  exit 0
fi
gcloud compute instances list --filter="labels.group=galaxy-vlm" \
  --format="csv[no-heading](name,zone.basename(),status,lastStartTimestamp,lastStopTimestamp,networkInterfaces[0].networkIP)" |
python3 gpu_hours.py "$@"
