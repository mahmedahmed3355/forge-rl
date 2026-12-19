#!/usr/bin/env bash
# Prepare a fresh Ubuntu GPU VM (Google Cloud / AWS) for forge-rl.
# Assumes the NVIDIA driver is installed (deep-learning images ship it).
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: use a GPU image with the NVIDIA driver installed." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "== installing Docker"
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER" || true

if ! dpkg -s nvidia-container-toolkit >/dev/null 2>&1; then
  echo "== installing the NVIDIA container toolkit (only needed for tasks that request GPUs)"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -y && sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
fi

sudo apt-get install -y python3-venv tmux >/dev/null
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip
pip install -e ".[train,vllm,dev]"

echo
echo "Done. Log out and back in (for the docker group), then:"
echo "  source .venv/bin/activate && forge doctor"
