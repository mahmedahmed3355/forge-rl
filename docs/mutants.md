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

Mutants are never copied into an image: training variants leave `solution/mutants/` out, and the agent
never sees `/solution`.
