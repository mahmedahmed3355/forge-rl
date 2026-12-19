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
