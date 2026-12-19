#!/usr/bin/env bash
# Run on the GPU machine that cannot run Docker itself (Kaggle, Colab, ...).
# Makes `docker` talk to the Docker daemon of another machine over SSH (through Tailscale if given).
#
# Inputs (environment variables):
#   FORGE_DOCKER_HOST_ADDR  Tailscale IP / hostname of the Docker machine   (required)
#   FORGE_DOCKER_USER       user on that machine (in its docker group)       (required)
#   FORGE_SSH_KEY           private key text (or FORGE_SSH_KEY_B64 = base64 of it, or FORGE_SSH_KEY_FILE=path);
#                           a new key is generated when none is given
#   FORGE_SSH_PORT          SSH port (default 22)
#   TS_AUTHKEY              Tailscale auth key; if set, joins your tailnet in userspace mode
#
# Prints the DOCKER_HOST to use, e.g.  forge run -s sandbox.docker_host=ssh://forge-docker
set -euo pipefail
: "${FORGE_DOCKER_HOST_ADDR:?set FORGE_DOCKER_HOST_ADDR}" "${FORGE_DOCKER_USER:?set FORGE_DOCKER_USER}"
PORT="${FORGE_SSH_PORT:-22}"
DOCKER_VERSION="${FORGE_DOCKER_CLI_VERSION:-27.3.1}"
SSH_DIR="${HOME}/.ssh"
mkdir -p "$SSH_DIR" && chmod 700 "$SSH_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "== installing the docker CLI ${DOCKER_VERSION} (client only)"
  curl -fsSL "https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_VERSION}.tgz" | tar -xz -C /tmp
  install -m 0755 /tmp/docker/docker /usr/local/bin/docker
fi
if ! command -v ssh >/dev/null 2>&1; then
  apt-get update -y >/dev/null && apt-get install -y openssh-client >/dev/null
fi

PROXY=""
if [ -n "${TS_AUTHKEY:-}" ]; then
  if ! command -v tailscale >/dev/null 2>&1; then
    echo "== installing Tailscale"; curl -fsSL https://tailscale.com/install.sh | sh >/dev/null 2>&1 || true
  fi
  SOCK=/tmp/tailscaled.sock
  if ! tailscale --socket="$SOCK" status >/dev/null 2>&1; then
    echo "== starting tailscaled (userspace networking: no root network changes needed)"
    nohup tailscaled --tun=userspace-networking --state=mem: --socket="$SOCK" >/tmp/tailscaled.log 2>&1 &
    sleep 3
    tailscale --socket="$SOCK" up --authkey="$TS_AUTHKEY" --hostname="forge-gpu-$(hostname | cut -c1-12)" --accept-dns=false
  fi
  PROXY="ProxyCommand $(command -v tailscale) --socket=$SOCK nc %h %p"
fi

KEY="$SSH_DIR/forge_docker"
if [ -n "${FORGE_SSH_KEY_B64:-}" ]; then
  printf '%s' "$FORGE_SSH_KEY_B64" | base64 -d > "$KEY"
elif [ -n "${FORGE_SSH_KEY:-}" ]; then
  printf '%s\n' "$FORGE_SSH_KEY" > "$KEY"
elif [ -n "${FORGE_SSH_KEY_FILE:-}" ]; then
  cp "$FORGE_SSH_KEY_FILE" "$KEY"
elif [ ! -f "$KEY" ]; then
  ssh-keygen -q -t ed25519 -N "" -f "$KEY"
  echo "== generated a key; authorise it on the Docker machine with:"
  echo "   bash host_setup.sh \"$(cat "$KEY.pub")\""
fi
chmod 600 "$KEY"
# Secrets stores often turn the key's newlines into spaces or CRLF: rebuild a valid OpenSSH key file.
python3 - "$KEY" <<'PY'
import re, sys
path = sys.argv[1]
text = open(path).read().replace("\r", "").strip()
match = re.match(r"(-----BEGIN [A-Z ]+-----)\s*(.*?)\s*(-----END [A-Z ]+-----)$", text, re.S)
if match:
    body = "".join(match.group(2).split())
    lines = [body[i:i + 70] for i in range(0, len(body), 70)]
    open(path, "w").write("\n".join([match.group(1), *lines, match.group(3)]) + "\n")
PY
if ! ssh-keygen -y -f "$KEY" >/dev/null 2>&1; then
  echo "error: the SSH private key is not valid. Store it base64-encoded instead:" >&2
  echo "  on your machine: base64 -w0 ~/forge_kaggle   -> secret FORGE_SSH_KEY_B64" >&2
  exit 1
fi

# One SSH connection is reused for every docker call (ControlMaster), which makes the hundreds of
# short `docker exec` calls of an RL run fast enough over the internet.
CONFIG="$SSH_DIR/config"
touch "$CONFIG" && chmod 600 "$CONFIG"
python3 - "$CONFIG" <<PY
import re, sys
path = sys.argv[1]
text = open(path).read()
text = re.sub(r"(?ms)^# forge-docker begin.*?^# forge-docker end\n?", "", text)
block = """# forge-docker begin
Host forge-docker
  HostName ${FORGE_DOCKER_HOST_ADDR}
  User ${FORGE_DOCKER_USER}
  Port ${PORT}
  IdentityFile ${KEY}
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
  ServerAliveInterval 30
  ControlMaster auto
  ControlPath ${SSH_DIR}/cm-%r@%h-%p
  ControlPersist 30m
  ${PROXY}
# forge-docker end
"""
open(path, "w").write(text.rstrip() + ("\n\n" if text.strip() else "") + block)
PY

echo "== testing the remote Docker daemon"
DOCKER_HOST=ssh://forge-docker docker version --format 'remote Docker {{.Server.Version}}'
echo
echo "Ready. Use:  export DOCKER_HOST=ssh://forge-docker   or   -s sandbox.docker_host=ssh://forge-docker"
