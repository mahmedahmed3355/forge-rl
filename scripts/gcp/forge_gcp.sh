#!/usr/bin/env bash
# Manage a Google Cloud GPU VM for forge-rl.
#
#   bash scripts/gcp/forge_gcp.sh quota            # do you have GPU quota in the region?
#   bash scripts/gcp/forge_gcp.sh create           # VM with 1x NVIDIA L4, Deep Learning image, 200 GB disk
#   bash scripts/gcp/forge_gcp.sh setup            # Docker + NVIDIA toolkit + forge-rl on the VM
#   bash scripts/gcp/forge_gcp.sh ssh              # open a shell on the VM
#   bash scripts/gcp/forge_gcp.sh stop | start     # stop billing for the GPU / resume later (disk is kept)
#   bash scripts/gcp/forge_gcp.sh delete           # delete the VM and its disk
#
# Settings (environment variables):
#   FORGE_VM=forge-rl  FORGE_ZONE=us-central1-a  FORGE_MACHINE=g2-standard-8 (1x L4, 8 vCPU, 32 GB)
#   FORGE_ACCELERATOR=   e.g. type=nvidia-tesla-t4,count=1 when FORGE_MACHINE is an n1-* type
#   FORGE_DISK_GB=200  FORGE_SPOT=false (true: much cheaper, but Google may stop the VM at any time;
#                      forge resume continues from the last checkpoint)
#   FORGE_IMAGE_FAMILY=auto (newest Deep Learning VM "common-cu*-ubuntu-2204" family)
#   FORGE_REPO=https://github.com/mahmedahmed3355/forge-rl
#
# GPUs are not available on a Free Trial billing account: upgrade it to a paid account (the remaining
# trial credit is kept) and request GPU quota first. See docs/cloud.md.
set -euo pipefail

VM="${FORGE_VM:-forge-rl}"
ZONE="${FORGE_ZONE:-us-central1-a}"
MACHINE="${FORGE_MACHINE:-g2-standard-8}"
DISK="${FORGE_DISK_GB:-200}"
SPOT="${FORGE_SPOT:-false}"
FAMILY="${FORGE_IMAGE_FAMILY:-auto}"
REPO="${FORGE_REPO:-https://github.com/mahmedahmed3355/forge-rl}"
REGION="${ZONE%-*}"

need_gcloud() {
  command -v gcloud >/dev/null 2>&1 || { echo "install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install" >&2; exit 1; }
  gcloud config get-value project >/dev/null 2>&1 || { echo "run: gcloud init" >&2; exit 1; }
}

image_family() {
  if [ "$FAMILY" != "auto" ]; then echo "$FAMILY"; return; fi
  gcloud compute images list --project deeplearning-platform-release \
    --filter="family~^common-cu[0-9]+-ubuntu-2204" --format="value(family)" | sort -uV | tail -1
}

case "${1:-help}" in
  quota)
    need_gcloud
    regional="$(gcloud compute regions describe "$REGION" --format=json)"
    global="$(gcloud compute project-info describe --format=json)"
    REGIONAL="$regional" GLOBAL="$global" REGION="$REGION" python3 - <<'PY'
import json, os
regional = json.loads(os.environ["REGIONAL"])["quotas"]
project = json.loads(os.environ["GLOBAL"])["quotas"]
print(f"GPU quota in {os.environ['REGION']} (limit / in use):")
for q in regional:
    if "GPU" in q["metric"]:
        print(f"  {q['metric']}: {q['limit']:g} / {q['usage']:g}")
for q in project:
    if q["metric"] == "GPUS_ALL_REGIONS":
        print(f"GPUS_ALL_REGIONS: {q['limit']:g} / {q['usage']:g}")
print("A limit of 0 means: request an increase in the console (IAM & Admin -> Quotas).")
PY
    ;;
  create)
    need_gcloud
    family="$(image_family)"
    [ -n "$family" ] || { echo "no Deep Learning VM image family found; set FORGE_IMAGE_FAMILY" >&2; exit 1; }
    args=(compute instances create "$VM" --zone "$ZONE" --machine-type "$MACHINE"
          --image-family "$family" --image-project deeplearning-platform-release
          --boot-disk-size "${DISK}GB" --boot-disk-type pd-balanced
          --maintenance-policy TERMINATE --metadata install-nvidia-driver=True)
    if [ -n "${FORGE_ACCELERATOR:-}" ]; then args+=(--accelerator "$FORGE_ACCELERATOR"); fi
    if [ "$SPOT" = "true" ]; then args+=(--provisioning-model SPOT --instance-termination-action STOP); fi
    echo "== creating $VM ($MACHINE, image family $family, zone $ZONE)"
    gcloud "${args[@]}"
    echo "== next: bash $0 setup   (the NVIDIA driver installs on first boot; setup waits for it)"
    ;;
  setup)
    need_gcloud
    gcloud compute ssh "$VM" --zone "$ZONE" --command "set -e
      echo '== waiting for the NVIDIA driver (first boot installs it)'
      for i in \$(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 15; done
      nvidia-smi --query-gpu=name,memory.total --format=csv
      [ -d forge-rl ] || git clone $REPO forge-rl
      cd forge-rl && git pull --ff-only && bash scripts/setup_cloud_vm.sh"
    echo "== ready: bash $0 ssh, then: cd forge-rl && source .venv/bin/activate && tmux new -s forge"
    ;;
  ssh)
    need_gcloud
    gcloud compute ssh "$VM" --zone "$ZONE"
    ;;
  stop)  need_gcloud; gcloud compute instances stop "$VM" --zone "$ZONE" ;;
  start) need_gcloud; gcloud compute instances start "$VM" --zone "$ZONE" ;;
  status)
    need_gcloud
    gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status,machineType.basename())"
    ;;
  delete)
    need_gcloud
    gcloud compute instances delete "$VM" --zone "$ZONE"
    ;;
  *)
    sed -n '2,24p' "$0"
    ;;
esac
