# Mutants: mistakes and exploits the tests must keep catching

The probes of `forge audit` try generic non-solutions (empty outputs, a wiped work dir, a planted reward
file...). They know nothing about a particular task. A **mutant** is task-specific: a script that solves the
task *wrongly* in one known way, or games it with one known trick, together with what it must fail.

```
solution/
  solve.sh
  steps/01-inference.sh ...
  mutants/
    constant-answers.sh      # the same made-up numbers from every endpoint
    sorted-batch.sh          # batch results in the wrong order
    reload-per-request.sh    # reads the weights file on every request
```

`forge audit` runs every mutant like the reference solution: as the agent user, with the whole `solution/`
folder at `/solution` (so a mutant can run `solve.sh` or a step first and then break one thing), and grades
it. The header says what the tests must catch:

```bash
#!/bin/bash
# forge-mutant: must-fail batching
bash /solution/solve.sh inference api        # everything right except batching
```

| Header | The mutant is caught when |
|---|---|
| `# forge-mutant: must-fail batching` | each listed milestone scores below 1 (several: `must-fail a b` or `a, b`) |
| `# forge-mutant: max-reward 0` | the reward is at most this |
| none | the reward is below 1 |
| `# forge-mutant: requirement 422 for numeric strings` | (no condition) names the requirement of the spec it breaks, for the coverage report; repeatable |

A mutant that does better than its header allows **survived**: the audit calls the task `weak` and says
which mutant got away with what. A mutant that cannot run (a bad header, a sandbox error) keeps the task
from being called `robust`. `forge validate` checks the headers (a `must-fail` name must be a milestone of
the task). In the audit table the `mutants` column shows `caught/total`. `--probe mutants` runs only them.

## Mutation coverage

`forge audit` adds a `mutation coverage` table (and `coverage` in `.forge/audit.json`) for every task with
mutants:

| Column | Meaning |
|---|---|
| score | mutants caught / mutants that ran |
| by milestone | for each milestone still open, the mutants whose `must-fail` names it, and how many were caught |
| no mutant for | open milestones no mutant targets: nothing shows their tests catch a mistake |
| requirements not caught | `requirement` tags with a surviving mutant |

`forge tasks stats` shows the static part without Docker: mutants per split, tasks without any, and
milestones that no mutant targets. Aim for a 100% score and no milestone without a mutant.

## Why keep them

* **Regression tests for the verifier.** Every time an exploit is found, by you, a probe, a review or a
  training trajectory, save it as a mutant. The tests can never quietly lose that check again: the CI
  audit fails the day they do.
* **Mutation testing of the tests.** For each requirement in the instruction, ask "what is the most likely
  wrong way to do this?" and write that as a mutant. If it survives, the tests do not check that
  requirement.
* **Milestone isolation.** A mutant that fixes everything except one milestone (`solve.sh a c`, then
  `must-fail b`) shows that milestone's tests catch that one gap on their own.

* **Training data.** A mutant of a training task is a realistic bug in a finished project, with tests that
  catch it: `forge tasks bugfixes` turns it into a debugging task (below).

The agent never sees a mutant or `/solution`: training variants leave `solution/mutants/` out, and a
bug-fix task's image deletes its one mutant and the solution before the agent starts.

## Bug-fix tasks

`forge tasks bugfixes` makes one training task per mutant of a training task:

```bash
forge tasks bugfixes                                  # every training task with milestones and mutants
forge tasks bugfixes --task orders-api --dry-run
forge tasks bugfixes --task orders-api --mutant stale-cache --no-hint
```

| task | the agent starts with | it is asked |
|---|---|---|
| `orders-api~stale-cache` | the reference solution with the `stale-cache` mutant applied | the original instruction, after a bug report |

* **The image.** The mutant runs as it does in `forge audit` (as the agent user, the solution at
  `/solution`): while the image is built, or, for a seeded task, when the episode starts, right after the
  seed command. The mutant and the solution are deleted before the agent starts.
* **The instruction.** A short bug report, then the original instruction. With `--hint` (the default) the
  report quotes the mutant's `requirement` lines, as a user would describe the symptom; `--no-hint` leaves
  the agent to find what broke from the specification and the tests it can run.
* **Grading.** The original tests and reference solution. `task.toml` gains `forge_bugfix_of`,
  `forge_mutant` and `forge_broken_milestones` (the mutant's `must-fail`). The milestones before the first
  broken one already pass when the agent starts (like a variant's), so `forge audit` and the progress
  metric count only the rest.
* **Validation.** `forge validate` checks that the untouched image passes the milestones before the bug
  and fails every broken one. A mutant that breaks an earlier milestone than its header says, or that
  breaks nothing at build time (it needs a running service), makes the bug-fix task invalid, and it is not
  trained on.

Only mutants with a `must-fail` header are used: one with only `max-reward` is usually an exploit (writing
the reward file, editing the tests) or a whole wrong solution, not one bug to find. Bug-fix tasks are made
only from **training** tasks: a test task's mutants describe its grader. They are generated: keep them out
of git (`tasks/train/*~*/` in `.gitignore`) and regenerate them with `--overwrite` after changing the task.

Why they help: a training set of a few dozen tasks has a few hundred mutants. Each bug-fix task is short,
starts from working code, and teaches what the original tasks do not: reading a project, running its
checks, and finding the one place that is wrong. Mixed with the original tasks and their variants, they
give GRPO many more groups with a mixed result to learn from. They do not crowd out the originals: with `train.sampling: balanced`
(the default) every task family gets the same share of draws, and its bug-fix tasks a quarter of it
(`train.sampling_shares`, see [configuration](configuration.md)).
