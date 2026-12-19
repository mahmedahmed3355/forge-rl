# Running on Google Cloud or AWS

forge-rl needs one Linux machine with an NVIDIA GPU and Docker. The task containers run on the same
machine as the trainer.

## Pick a machine

| model (`model.name`) | GPU memory | Google Cloud | AWS |
|---|---|---|---|
| Qwen3-0.6B / 1.7B | 24 GB | `g2-standard-8` (1× L4) | `g6.2xlarge` (1× L4) |
| Qwen3-4B | 40–48 GB | `a2-highgpu-1g` (1× A100 40GB) | `g6e.2xlarge` (1× L40S) |
| Qwen3-8B | 80 GB | `a2-ultragpu-1g` (1× A100 80GB) | A100 80GB / H100 instances (`p4de`, `p5` families) |

Instance names and prices change; check the provider's GPU list for your region before you create the machine.

Give the machine enough CPU cores and RAM for the containers too: `sandbox.max_concurrency` containers at
`default_cpus` / `default_memory_mb` each (8 × 2 CPUs × 4 GB by default). 200 GB of disk is comfortable
for images, checkpoints and the model cache.

Use a deep-learning image with the NVIDIA driver pre-installed:

* Google Cloud: *Deep Learning VM* (e.g. `common-cu124` family).
* AWS: *Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*.

## Set up the machine

```bash
git clone https://github.com/mahmedahmed3355/forge-rl && cd forge-rl
bash scripts/setup_cloud_vm.sh        # Docker, NVIDIA container toolkit, Python venv, forge-rl
source .venv/bin/activate
forge doctor
```

## Run inside tmux

Training takes hours; run it in `tmux` so a dropped SSH connection does not stop it:

```bash
tmux new -s forge
forge run -s model.name=Qwen/Qwen3-4B
# detach: Ctrl-b d      re-attach: tmux attach -t forge
```

From another shell: `forge status` shows the stages and the live training reward. If the machine stops
(spot/preemptible instances), start it again and run `forge resume`: finished stages are skipped and GRPO
continues from its last checkpoint.

## Multiple GPUs

With more than one GPU, the train stage is launched with `accelerate launch --num_processes <gpus>`
automatically (each process runs its own colocated vLLM). For larger setups use
`train.vllm_mode: server` with `trl vllm-serve` on dedicated GPUs; see the TRL documentation.

## Getting results off the machine

* `runs/<run>/report/report.html` is a single file: copy it with `gcloud compute scp` / `scp`.
* `forge export --push-to-hub your-name/terminal-agent` uploads the merged model to the Hugging Face Hub
  (private by default; run `huggingface-cli login` first).
* Copy the whole `runs/<run>` folder to a bucket (`gsutil -m cp -r` / `aws s3 sync`) to keep checkpoints.

## Costs

The GPU is billed while the machine runs, even when idle. Stop or delete the VM when the run finishes;
checkpoints and reports survive on the disk if you only stop it.
