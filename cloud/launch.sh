#!/usr/bin/env bash
# Create one single-L4 VM for a job:  cloud/launch.sh <job> [max-hours] [idle-minutes] [fallback] [first-zone]
# "fallback" tries every other zone that offers the GPU. first-zone is where in the zone list to start (default 0),
# so that several launches at once do not all ask the same zone.
# The VM is named galaxy-<job>, labelled into the group, powers itself off when
# its job goes quiet (see startup.sh) and is stopped by the platform after
# max-hours whatever happens.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
JOB="$1"; MAX_HOURS="${2:-12}"; IDLE="${3:-20}"
NAME="galaxy-${JOB}"
if [ "${4:-}" = fallback ]; then ZONES+=("${FALLBACK_ZONES[@]}"); fi
FIRST_ZONE=$(( ${5:-0} % ${#ZONES[@]} )); ZONES=("${ZONES[@]:$FIRST_ZONE}" "${ZONES[@]:0:$FIRST_ZONE}")
if [ -n "$(group_zone "$NAME")" ]; then echo "$NAME already exists" >&2; exit 3; fi
for ZONE in "${ZONES[@]}"; do
  if gcloud compute instances create "$NAME" --zone "$ZONE" \
      --machine-type "$MACHINE" --accelerator "$GPU" \
      --maintenance-policy TERMINATE --provisioning-model STANDARD \
      --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
      --boot-disk-size "${DISK_GB}GB" --boot-disk-type pd-balanced \
      --labels "${GROUP_LABEL},job=${JOB}" \
      --max-run-duration "${MAX_HOURS}h" --instance-termination-action STOP \
      --no-service-account --no-scopes \
      --metadata "idle-minutes=${IDLE}" \
      --metadata-from-file startup-script=startup.sh; then
    echo "created $NAME in $ZONE"
    exit 0
  fi
  echo "no luck in $ZONE, trying the next zone" >&2
done
echo "could not create $NAME in any zone" >&2
exit 1
