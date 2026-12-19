# Changelog

## 0.2.0 (unreleased)

First release as `terminal-forge-rl`.

### Added
* Harbor / Terminal-Bench 2.x task format, including the **separate verifier** mode with `artifacts`.
* `forge validate`: layout, image build, oracle passes on every run, no-op scores 0, no leaks of tests or
  solution, no train/test contamination; results cached per task content.
* Docker sandbox with a **security profile** (`standard` / `strict` / `off`), resource limits and
  guaranteed cleanup (finally blocks, atexit, SIGTERM, `forge cleanup`).
* **Grading isolation**: agent processes are killed before shared-mode grading; separate mode grades in a
  fresh container.
* **One reward policy** (`forge_rl/reward.py`) for training and evaluation, recording raw verifier reward,
  penalty, final reward and reasons.
* Tool registry (`run_command`, `read_file`, `write_file`) shared by evaluation and TRL training.
* Batched multi-turn agent loop with vLLM, transformers or any OpenAI-compatible endpoint; robust to backend
  failures and partial batches.
* Pipeline: validate → baseline → calibrate → SFT warm-up → multi-turn GRPO (TRL `environment_factory`) →
  checkpoint evaluation → report, resumable, GPU stages in separate processes.
* Report: pass@k with bootstrap CIs, paired before/after test, learning curve, per-category results with
  unseen domains, behaviour changes, cost per solved attempt, training health (reward, zero-signal groups,
  KL, entropy, gradient norm, throughput, GPU memory, latency breakdown, rollout outcome mix),
  reward-hacking checks.
* `forge compare` for seed studies and ablations.
* Trajectory store (`forge traj`): every evaluation, calibration, warm-up and GRPO attempt with task
  version, reward breakdown, token ids, tool mask and sampling log-probs; safe RFT / DPO exports.
* Remote Docker host (`sandbox.docker_host`) with Tailscale/SSH setup scripts and a Kaggle notebook.
* Google Cloud VM script (`scripts/gcp/forge_gcp.sh`).
* CLI (`init`, `doctor`, `validate`, `eval`, `run`, `resume`, `status`, `report`, `compare`, `export`,
  `cleanup`) and Python API.
* Docs (English and Arabic), CI (tests, Docker, CPU training smoke test, Harbor contract, lint, types,
  dependency audit), PyPI release workflow.
