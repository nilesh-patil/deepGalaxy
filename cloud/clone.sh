#!/usr/bin/env bash
# Make more VMs for a job from a snapshot of its first one, with the environment, dataset and model already on disk.
#   cloud/clone.sh snapshot <job>                    snapshot the disk of galaxy-<job> (once; kept until "forget")
#   cloud/clone.sh worker <job> <n> [max-hours] [idle-minutes]   create galaxy-<job>-w<n> from that snapshot
#   cloud/clone.sh first <job> <from-job> [max-hours] [idle-minutes]   create galaxy-<job>, a new job's first VM,
#                                                    from the snapshot of another job (same environment and dataset)
#   cloud/clone.sh forget <job>                      delete the snapshot
# Workers carry the group label and the same power-off rules as every other VM of the group.
# The first region is filled first; the other regions are tried when it has no GPU to give.
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
ACTION="$1"; JOB="$2"
SNAP="galaxy-${JOB}-disk"
if [ "$ACTION" = first ]; then SNAP="galaxy-${3}-disk"; fi
has_snapshot() { [ -n "$(gcloud compute snapshots list --filter="name=('$SNAP') AND labels.group=galaxy-vlm" --format="value(name)")" ]; }
case "$ACTION" in
  snapshot)
    if has_snapshot; then echo "$SNAP exists"; exit 0; fi
    VM="$(vm_name "$JOB")"; ZONE="$(group_zone "$VM")"
    [ -n "$ZONE" ] || { echo "$VM is not a VM of this group" >&2; exit 1; }
    # sync first: files written in the last half minute can still be in the page cache and would be empty in the snapshot
    if [ "$(gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)")" = RUNNING ]; then
      SYNCED="$(timeout 600 ./ssh.sh "$JOB" "sync && echo SYNCED" 2> /dev/null || true)"
      [[ "$SYNCED" == *SYNCED* ]] || { echo "could not write out the disk of $VM before its snapshot; no snapshot taken" >&2; exit 6; }
    fi
    gcloud compute snapshots create "$SNAP" --source-disk "$VM" --source-disk-zone "$ZONE" \
      --labels "${GROUP_LABEL},job=${JOB}" --quiet
    echo "created $SNAP" ;;
  worker|first)
    if [ "$ACTION" = first ]; then
      MAX_HOURS="${4:-13}"; IDLE="${5:-20}"; NAME="galaxy-${JOB}"; LABEL="${JOB}"
    else
      N="$3"; MAX_HOURS="${4:-12}"; IDLE="${5:-20}"; NAME="galaxy-${JOB}-w${N}"; LABEL="${JOB}-w${N}"
    fi
    has_snapshot || { echo "no snapshot $SNAP" >&2; exit 4; }
    if [ -n "$(group_zone "$NAME")" ]; then echo "$NAME already exists" >&2; exit 3; fi
    mkdir -p ../runs/zones_out
    for ZONE in "${ZONES[@]}" "${FALLBACK_ZONES[@]}"; do
      # a refusal takes minutes, so a worker skips zones that had no GPU in the last 15; a job's first VM asks them all
      if [ "$ACTION" = worker ] && [ -n "$(find ../runs/zones_out -name "$ZONE" -mmin -15 2>/dev/null)" ]; then continue; fi
      if gcloud compute instances create "$NAME" --zone "$ZONE" \
          --machine-type "$MACHINE" --accelerator "$GPU" \
          --maintenance-policy TERMINATE --provisioning-model STANDARD \
          --create-disk "boot=yes,auto-delete=yes,source-snapshot=${SNAP},size=${DISK_GB}GB,type=pd-balanced" \
          --labels "${GROUP_LABEL},job=${LABEL}" \
          --max-run-duration "${MAX_HOURS}h" --instance-termination-action STOP \
          --no-service-account --no-scopes \
          --metadata "idle-minutes=${IDLE}" \
          --metadata-from-file startup-script=startup.sh > /dev/null 2>&1; then
        echo "created $NAME in $ZONE"
        exit 0
      fi
      touch "../runs/zones_out/$ZONE"
    done
    echo "could not create $NAME in any zone" >&2
    exit 1 ;;
  forget)
    if has_snapshot; then gcloud compute snapshots delete "$SNAP" --quiet; fi ;;
  *) echo "unknown action $ACTION" >&2; exit 2 ;;
esac
