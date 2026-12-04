# Shared settings for the job VM group. Sourced by the other scripts.
GROUP_LABEL="group=galaxy-vlm"
REGION="us-central1"
ZONES=("us-central1-a" "us-central1-b" "us-central1-c")
FALLBACK_ZONES=("asia-southeast1-a" "asia-southeast1-b" "asia-southeast1-c" "asia-east1-a" "asia-east1-b" "asia-east1-c" "asia-northeast3-a" "asia-northeast3-b" "asia-northeast1-a" "asia-northeast1-b" "asia-northeast1-c" "asia-south1-a" "asia-south1-b" "asia-south1-c"
  "us-east4-c" "us-east4-a" "europe-west4-a" "europe-west4-b" "europe-west4-c" "europe-west1-b" "europe-west1-c" "europe-west3-a" "europe-west3-b" "europe-west2-a" "europe-west2-b" "europe-west6-b" "europe-west6-c"
  "northamerica-northeast1-b" "northamerica-northeast1-c" "northamerica-northeast2-a" "northamerica-northeast2-b" "us-west4-a" "us-west4-c" "us-east1-b" "us-east1-c" "us-east1-d" "us-west1-a" "us-west1-b" "us-west1-c"
  "me-central2-a" "me-central2-c")   # every other zone that offers the GPU, tried when the first region is out of them; the regions that had some when last asked come first
MACHINE="g2-standard-8"
GPU="type=nvidia-l4,count=1"
IMAGE_FAMILY="pytorch-2-9-cu129-ubuntu-2204-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"
DISK_GB="${DISK_GB:-200}"   # GB; a job that needs more room sets it in the environment

# Zone of a VM, but only if it carries the group label. Every script that
# changes a VM goes through this, so nothing outside the group is touched.
group_zone() {
  gcloud compute instances list --filter="name=('$1') AND labels.group=galaxy-vlm" \
    --format="value(zone.basename())" | head -n1
}

# The VM a job name stands for: galaxy-<job>, or, when no zone had a GPU for a new VM and a VM that another job
# had finished with serves as this job's first VM (it keeps its own name), the name in runs/first_vm/<job>.
vm_name() {
  local given="${BASH_SOURCE[0]%/*}/../runs/first_vm/$1"
  if [ -s "$given" ]; then echo "galaxy-$(head -n1 "$given")"; else echo "galaxy-$1"; fi
}
