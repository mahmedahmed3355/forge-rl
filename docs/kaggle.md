# Training on Kaggle (or Colab) with a remote Docker host

> **Status: not working on Kaggle.** In our tests the Kaggle session restarted every time Tailscale
> started, so the notebook never reached the Docker host. Kaggle does not allow this setup; use a cloud
> GPU VM instead ([cloud.md](cloud.md)). The remote Docker host itself (`sandbox.docker_host`) works and is
> tested, so the same scripts are useful wherever the GPU machine may open an SSH connection.

Free notebook GPUs cannot run Docker, and forge-rl runs every agent attempt in a container. The fix:
train on the notebook's GPU, run the containers on another machine that has Docker (your laptop, a small
cloud VM, a home server). The two talk over SSH through Tailscale, a free private network, so nothing is
exposed to the internet.

```text
Kaggle notebook (GPU)                          your machine (Docker)
forge run  ── docker CLI ── ssh ── Tailscale ──► sshd ─► Docker daemon ─► task containers
```

forge-rl only needs `DOCKER_HOST`; everything else (building images, `docker exec`, copying tests and
artifacts) goes through the normal Docker CLI. One SSH connection is reused for all calls
(`ControlMaster`), which keeps the hundreds of short commands of an RL run fast enough.

## 1. Your machine (once)

```bash
git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
ssh-keygen -t ed25519 -N "" -f ~/forge_kaggle             # a key just for the notebook
bash scripts/remote_docker/host_setup.sh "$(cat ~/forge_kaggle.pub)"
```

`host_setup.sh` installs Docker, the OpenSSH server and Tailscale if missing, logs the machine in to
Tailscale (a browser link) and authorises the key. It prints the two values the notebook needs:
`FORGE_DOCKER_HOST_ADDR` (the machine's Tailscale IP) and `FORGE_DOCKER_USER`.

In the [Tailscale admin console](https://login.tailscale.com/admin/settings/keys) create an **auth key**
(tick *Reusable* and *Ephemeral*, so notebook sessions disappear from your network when they end).

## 2. The notebook

Open `scripts/kaggle/forge_rl_kaggle.ipynb` on Kaggle (*File → Import notebook*), then:

* *Settings*: Accelerator **GPU T4 x2** (or T4), **Internet on** (needs a verified phone number).
* *Add-ons → Secrets*:

| secret | value |
|---|---|
| `TS_AUTHKEY` | the Tailscale auth key |
| `FORGE_SSH_KEY` | contents of `~/forge_kaggle` (the private key) |
| `FORGE_DOCKER_HOST_ADDR` | printed by `host_setup.sh` |
| `FORGE_DOCKER_USER` | printed by `host_setup.sh` |

If a multi-line secret causes trouble, store `base64 -w0 ~/forge_kaggle` as `FORGE_SSH_KEY_B64` instead
and change the secrets cell accordingly.

Run the cells. `scripts/remote_docker/client_setup.sh` joins Tailscale in userspace mode (no network
changes inside Kaggle), installs the Docker CLI, writes the SSH config and checks the remote daemon. The
project uses `scripts/kaggle/kaggle.yaml`: Qwen3-0.6B, short episodes, 4 containers at a time.

## 3. While it runs

* Keep your machine awake and online. Containers use its CPU and memory (4 at a time by default:
  `sandbox.max_concurrency`).
* Kaggle sessions and weekly GPU hours are limited. Everything lives in `/kaggle/working/demo`; save the
  notebook version to keep it, attach that output as a dataset in the next session, copy it back and run
  `forge resume <run>`. Training restarts from the last checkpoint.
* `forge status` shows the stages and the live training reward.

## Without Kaggle

The same setup works from any GPU machine that cannot run Docker: set
`sandbox.docker_host: ssh://forge-docker` (or export `DOCKER_HOST`) after running `client_setup.sh` there.
Without Tailscale (both machines on one network), leave `TS_AUTHKEY` empty and use the machine's normal
address.

## Limits

* Every command crosses the network: expect slower episodes than with local Docker.
* T4 GPUs have no bfloat16; forge-rl switches evaluation to float16 automatically. The Kaggle profile uses
  plain transformers generation (`train.use_vllm: false`) because P100 GPUs are not supported by vLLM; on
  a T4 you can try `-s train.use_vllm=true` once a first run succeeds.
* Image builds happen on your machine and download base images there.
