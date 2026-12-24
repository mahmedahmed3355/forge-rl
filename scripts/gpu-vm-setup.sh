#!/usr/bin/env bash
# Prepare a fresh Ubuntu 22.04 / 24.04 GPU machine (a full VM, not a container) for forge-rl:
# Docker, the NVIDIA container toolkit, and forge-rl with the training extras in a virtual env.
#
#   curl -fsSL https://raw.githubusercontent.com/mahmedahmed3355/forge-rl/main/scripts/gpu-vm-setup.sh -o setup.sh
#   less setup.sh            # read it first
#   bash setup.sh            # then: source ~/forge-env/bin/activate && forge doctor
#
# It needs sudo and a working NVIDIA driver (nvidia-smi). It changes nothing else, and running it again is safe.
set -euo pipefail

FORGE_SOURCE="${FORGE_SOURCE:-git+https://github.com/mahmedahmed3355/forge-rl}"
VENV="${VENV:-$HOME/forge-env}"

say() { printf '\n== %s\n' "$*"; }

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi does not work: install the NVIDIA driver first (most GPU images have it)." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

say "Docker"
if ! command -v docker >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y docker.io
fi
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"

say "NVIDIA container toolkit (GPU tasks in containers)"
if ! command -v nvidia-ctk >/dev/null 2>&1; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

say "Python and forge-rl ($FORGE_SOURCE)"
sudo apt-get install -y python3-venv python3-pip git
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install "terminal-forge-rl[train,vllm] @ $FORGE_SOURCE"

say "Check"
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L
sudo -u "$USER" "$VENV/bin/forge" version
cat <<DONE

Done. Log out and in again (or run: newgrp docker) so Docker works without sudo, then:

    source $VENV/bin/activate
    forge doctor
    forge experiment check experiments/first-run.yaml
DONE
