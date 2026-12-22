# Containers on another machine (remote Docker host)

forge-rl talks to Docker through the `docker` CLI, so the containers can run on a different machine from the
model: useful when the GPU machine cannot run Docker itself, or when you want the containers on a bigger box.

```yaml
# forge.yaml on the GPU machine
sandbox:
  docker_host: ssh://forge-docker      # sets DOCKER_HOST for every docker call
```

## 1. The Docker machine (once)

```bash
git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
ssh-keygen -t ed25519 -N "" -f ~/forge_docker            # a key only for this
bash scripts/remote_docker/host_setup.sh "$(cat ~/forge_docker.pub)"
```

The script installs Docker, an SSH server and (optionally) Tailscale if they are missing, authorises the key
and prints the address and user to connect to. Use Tailscale (or any private network / VPN) rather than
opening SSH to the internet.

## 2. The GPU machine

```bash
FORGE_DOCKER_HOST_ADDR=100.x.y.z FORGE_DOCKER_USER=me FORGE_SSH_KEY_FILE=~/forge_docker \
  bash scripts/remote_docker/client_setup.sh
docker -H ssh://forge-docker info        # should print the Docker machine's info
```

`client_setup.sh` installs the Docker CLI if needed and writes an SSH config entry `forge-docker` with
connection sharing (one SSH connection reused for every `docker` call). The key can also come from
`FORGE_SSH_KEY` or, base64-encoded, `FORGE_SSH_KEY_B64` (for environments that mangle multi-line secrets).

## Limits

* Every `docker exec` crosses the network: keep the machines close (same region / LAN).
* Images are built on the Docker machine; it needs the disk space and network access for them.
* Tested with a local SSH server in CI (`FORGE_TEST_DOCKER_HOST`); notebook platforms that restrict long
  running network tunnels may not allow it. Kaggle, in our tests, restarts the session when a VPN starts.
