#!/usr/bin/env bash
# Run on the machine that will run the task containers (for example your Ubuntu laptop).
# It needs: Docker, an SSH server, and (to be reachable from a remote GPU machine) Tailscale or another VPN.
#
#   bash host_setup.sh "<public key printed by client_setup.sh>"      # or: bash host_setup.sh
#
set -euo pipefail
PUBKEY="${1:-}"

if ! command -v docker >/dev/null 2>&1; then
  echo "== installing Docker"; curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER" || true

# A broken third-party apt source elsewhere on the machine makes `apt-get update` fail; that must not
# stop us, so update errors are reported but ignored and the install itself is what is checked.
apt_update() { sudo apt-get update -y || echo "warning: apt-get update reported errors (see above); continuing"; }

if ! command -v sshd >/dev/null 2>&1 && [ ! -x /usr/sbin/sshd ]; then
  echo "== installing the OpenSSH server"
  apt_update
  sudo apt-get install -y openssh-server
fi
sudo systemctl enable --now ssh 2>/dev/null || sudo service ssh start
echo "== SSH server: $(systemctl is-active ssh 2>/dev/null || echo unknown)"

if ! command -v tailscale >/dev/null 2>&1; then
  echo "== installing Tailscale (private network between this machine and the GPU notebook)"
  curl -fsSL https://tailscale.com/install.sh | sh || true
  if ! command -v tailscale >/dev/null 2>&1; then
    # The official script stops when apt-get update fails, but by then the Tailscale repository is set up.
    apt_update
    sudo apt-get install -y tailscale
  fi
fi
sudo systemctl enable --now tailscaled 2>/dev/null || true
if ! tailscale ip -4 >/dev/null 2>&1; then
  echo "== log this machine in to your Tailscale account (a browser link follows)"
  sudo tailscale up
fi

if [ -n "$PUBKEY" ]; then
  mkdir -p ~/.ssh && chmod 700 ~/.ssh
  touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  grep -qxF "$PUBKEY" ~/.ssh/authorized_keys || echo "$PUBKEY" >> ~/.ssh/authorized_keys
  echo "== the notebook's key is authorised"
fi

echo
echo "Done. Use these values in the notebook:"
echo "  FORGE_DOCKER_HOST_ADDR=$(tailscale ip -4 2>/dev/null | head -1)"
echo "  FORGE_DOCKER_USER=$USER"
echo "Keep this machine awake and online while training runs."
