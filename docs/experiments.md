# Running experiments

A single run tells you whether the trained agent beats the base model on your held-out tasks. To claim
*why* it improved, run the comparisons below and line them up with `forge compare`.

## What every run already measures

| label in `runs/<run>/eval/` | model |
|---|---|
| `baseline` | the base model |
| `warmup` | the model after SFT warm-up, before any RL (only when warm-up ran) |
| `step-N` | every GRPO checkpoint (learning curve) |
| `final` | the final GRPO adapter |

All of them use the same held-out tasks, attempts, temperature, tools and reward policy. pass@k uses the
unbiased estimator; every number comes with a 95% bootstrap interval over tasks, and the before/after
change uses a paired bootstrap.

## Seeds

Training is noisy. Repeat the same configuration with different seeds:

```bash
for s in 1 2 3; do forge run --name seed-$s -s train.seed=$s; done
forge compare seed-1 seed-2 seed-3
```

`forge compare` reports mean ± spread of the final pass@1 and flags the study as a seed study when
`train.seed` is the only difference.

## Ablations

| question | runs to compare |
|---|---|
| Did RL add anything beyond warm-up? | `warmup` vs `final` inside the same run |
| Is warm-up needed? | default run vs `-s warmup.enabled=false` |
| Is it just more attempts? | base `pass@k` vs trained `pass@1` (both in the report) |
| Does the teacher matter? | `warmup.teacher` set vs unset |
| Group size | `-s train.num_generations=4` vs `8` vs `16` |
| KL regularisation | `-s train.beta=0` vs `-s train.beta=0.01` |
| Tools | `-s agent.tools=[run_command]` vs `[run_command,read_file,write_file]` |

`forge compare` lists the config keys that differ between runs, so each comparison is explicit.

## Generalisation

Give the test split categories that do not appear in training (set `[metadata].category` in each task).
The report marks those categories as *unseen* and reports pass@1 on them separately: improvement there is
evidence of transfer rather than memorisation.

## Cost

The report records generated tokens and wall-clock seconds per solved attempt, before and after training,
and the training time in GPU-hours, so improvements can be weighed against their cost.

## Good practice

* Keep test tasks held out for the whole project, not just one run.
* Look at the validation report first: a broken oracle or a test that passes on its own invalidates any
  score.
* Read some trajectories (`eval/*.trajectories.jsonl`) of newly solved tasks and check the reward-hacking
  section before trusting a jump.

## Experiment files

When a study is several runs (arms × seeds), describe it once and let `forge experiment` run it:

```yaml
# experiments/first-run.yaml
name: first-run
project: ..                       # the project folder (forge.yaml, tasks/), relative to this file
set:                              # shared by every run (the same keys as -s)
  model.name: Qwen/Qwen3-4B
  reward.clean_room: check
  reward.honeypots: true
arms:                             # what each run changes
  outcome: {reward.milestones: all}     # 1 only when every milestone passes
  mean: {reward.milestones: mean}
  gated: {reward.milestones: gated}
seeds: [1, 2, 3]                  # optional; one run per arm and seed
held_out:                         # optional: other validated project folders
  ai-code-eval: ../../ai-code-evaluation-benchmarks/forge-project
preflight: {min_gpus: 1, min_disk_gb: 100}
```

```bash
forge experiment plan experiments/first-run.yaml     # the runs and their settings; runs nothing
forge experiment check experiments/first-run.yaml    # Docker, GPUs, disk, configs, tasks, held-out projects
forge experiment run experiments/first-run.yaml      # everything; run it again to continue after a stop
forge experiment status experiments/first-run.yaml   # where each run stands, and the results so far
```

* Every run is a normal `forge run` (`runs/<name>-<arm>[-s<seed>]`), so `forge status`, `forge report` and
  `forge compare` work on it. `run` first runs the checks and starts nothing if one fails; running it again
  skips every finished stage and evaluation, so a machine that went away costs only the stage it was in.
* **One baseline.** When the arms differ only in training settings (`train.*`, `warmup.*`, `calibration.*`,
  `reward.milestones`, `reward.shaping`), the first run evaluates the base model and the others reuse it.
  `reward.milestones` changes an episode's mean reward, not pass@k (an episode passes when every milestone
  passes, in every mode) or milestone progress, which is what the summary compares. `share_baseline: false`
  turns this off.
* **Held-out projects** are evaluated with `forge eval`: the base model once, then each run's final model.
  Validate them first (`forge validate --project <dir>`); `check` says so if one is not.
* `--arm NAME` runs only some arms; `--no-gpu` runs on the CPU (a smoke test with a tiny model).
* The summary (`<experiment>/summary.md` next to the file, and `summary.json`) has one row per run:
  baseline and final pass@1, pass@1 on test tasks whose combination of domains is seen / unseen in
  training, milestone progress, the share of final-evaluation episodes with a reward-hacking flag, and
  pass@1 on each held-out project.

On a fresh GPU machine, `scripts/gpu-vm-setup.sh` installs Docker, the NVIDIA container toolkit and
forge-rl (read it before you run it). It needs a full VM with an NVIDIA driver: Docker does not run inside
most GPU *containers* (RunPod pods, Vast container instances).
