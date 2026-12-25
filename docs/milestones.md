# Milestones, training variants and compositional splits

Long tasks give reinforcement learning almost no signal when the reward is 0 until the very end. forge
supports three things that help, all declared in `task.toml` under `[metadata]` (Harbor ignores it, so the
tasks still run anywhere):

```toml
[metadata]
forge_tier = 2                                   # 1 single domain, 2 multi-domain, 3 long project
forge_domains = ["backend", "cache", "deploy"]   # what the task combines
forge_milestones = ["api", "cache", "deploy"]    # in dependency order
```

[CrossStack-Bench](https://github.com/mahmedahmed3355/CrossStack-Bench) is built this way; its
`CONTRIBUTING.md` has the full task checklist.

## Milestones

The verifier writes one score per milestone, without a `reward` key:

```json
{"api": 1, "cache": 0, "deploy": 0}
```

forge turns them into one reward with `reward.milestones`:

| mode | reward for the example | meaning |
|---|---|---|
| `mean` (default) | 1/3 | share of milestones passed (Harbor's rule for a reward.json without `reward`) |
| `gated` | 1/3 | share passed in order from the first: `{"api": 1, "cache": 0, "deploy": 1}` also gives 1/3 |
| `all` | 0 | 1 only when every milestone passes |

A `reward` key in `reward.json` always wins. Keep each milestone's tests independent (the cache tests must
not need correct totals): the order lives in `forge_milestones`, and `gated` applies it.

What forge checks:

* `forge validate`: the reference solution writes a score for every milestone and passes them all;
  doing nothing passes **none** (a warning names any milestone it passes; passing all of them is invalid).
* `forge audit`: every non-solution probe is judged milestone by milestone. A task is `weak` when any
  probe passes a milestone that doing nothing does not, and the report names the milestone.
* `forge eval` and the run report: pass rate per milestone for every task, and the share of open
  milestones passed per episode (base vs trained). A tampering episode scores 0 on every milestone.

## Training variants

With one solution step per milestone, in `solution/steps/`:

```
solution/
├── solve.sh            # runs every step in order
└── steps/
    ├── 01-api.sh
    ├── 02-cache.sh
    └── 03-deploy.sh
```

`forge tasks variants` writes a variant per later milestone, next to the task:

```bash
forge tasks variants                 # every training task with milestones and steps
forge tasks variants --task orders-api --dry-run
```

| variant | built with | the agent starts at |
|---|---|---|
| `orders-api@cache` | step 01 | `cache` (api already passes) |
| `orders-api@deploy` | steps 01 and 02 | `deploy` |

The steps run while the variant's image is built, as the task's agent user; only the steps before the start
milestone are copied into the build, and they are deleted afterwards. The variant keeps the same
instruction, tests and full solution, and its `task.toml` gains `forge_variant_of` and
`forge_start_milestone`. `forge validate` then checks that the untouched variant passes exactly the
milestones it starts with, and `forge audit` does not count those against it. The curriculum
(`train.curriculum: learnability`) can then pick the starting point that suits the model.

Rules for the steps (forge enforces the first two):

* one step per milestone, named `NN-<milestone>.sh`, numbered in the order of `forge_milestones`;
* variants are made only from **training** tasks: a model that trained on part of a test task has seen it;
* steps only edit files (no network, no running services) and can run twice;
* a step that rewrites a whole file must not undo an earlier step.

Variants are generated: keep them out of git (`tasks/train/*@*/` in `.gitignore`) and regenerate them with
`--overwrite` after changing the task.

The task's mutants give another kind of generated training task: the finished project with one mistake
put back in. See [bug-fix tasks](mutants.md#bug-fix-tasks).

## Compositional splits

With `forge_domains` on every task, the test split can measure whether an agent **combines** skills it
learned separately:

1. a test task's combination of domains appears in no training task;
2. every domain of a test task appears in training.

`forge validate` and `forge tasks stats` print every test task that breaks a rule. `forge tasks pull
--split auto` refuses tasks that declare `forge_domains` or `forge_milestones`, because a random split would
break the benchmark's own; pull each split on its own with `--path` and `--split`. The run report shows
results by tier and by domain combination, marking the combinations training never saw.
