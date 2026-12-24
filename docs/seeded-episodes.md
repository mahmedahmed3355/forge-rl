# Seeded episodes

GRPO runs the same task many times. If its data never changes, a model can learn the answer of the task
instead of how to solve it, and an answer copied from one episode works in the next. A **seeded** task
makes new data for every episode from a seed, and its tests check the answer for that seed.

## Writing a seeded task

Add one line to `[metadata]`: a command that makes the episode's data.

```toml
[metadata]
forge_seed_command = "python3 /opt/make_data.py"
```

When an episode starts (after the container and its healthcheck are up, before the agent's first
command), forge runs it **as root** with `FORGE_SEED` set to the episode's seed. The tests run with the same
`FORGE_SEED` in their environment, so they can compute what the right answer is for this episode.

```python
# /opt/make_data.py (copied into the image by the Dockerfile)
import os, random
rng = random.Random(int(os.environ["FORGE_SEED"]))
batch_size = rng.choice([4, 6, 8])
...
```

Rules that keep it fair:

* The same seed must always give the same data (use `random.Random(seed)`, `numpy.random.default_rng(seed)`,
  `torch.Generator().manual_seed(seed)`; no clock, no unseeded randomness).
* Vary what the solution should handle, not the specification: sizes, values, orders, a partial last batch.
  The instruction stays the same for every seed.
* Every seed must be solvable by the reference solution. `forge validate` runs it on `validation.oracle_runs`
  episodes, each with its own seed, and lists them (`seeds` check); a failing run names its seed.
* The agent never sees `FORGE_SEED` (it is set only for the seed command and the tests). The data it makes is
  of course visible: that is the task.

## Seeds forge picks

| `sandbox.episode_seed` | Seed |
|---|---|
| `null` (default) | a new random seed every episode |
| a number | that seed for every episode |

The seed is recorded with every episode (`verify.seed` in trajectories and evaluation files). To reproduce
one, run it again with `-s sandbox.episode_seed=<seed>`.

## With the other features

* **Clean room** (`reward.clean_room`): the fresh container runs the seed command with the same seed
  before the deliverables are put back, so the tests see the same episode.
* **Separate verifier**: the tests get `FORGE_SEED`; the verifier container does not run the seed command
  (it receives only the declared artifacts), so tests that need the data make it themselves from the seed.
* **Training variants** (`forge tasks variants`): a variant cannot run the earlier solution steps at image
  build, because the data does not exist yet. For a seeded task the variant's image only carries the steps
  (`/opt/forge-steps`); forge runs them as the agent right after the seed command, then deletes them, so the
  agent starts at the later milestone on this episode's data and never sees the steps
  (`forge_start_steps` in the variant's `task.toml`).
* **Audit** and **validation** run seeded tasks like any other: every run gets its own seed.

If the seed command fails, the episode does not start (an environment error, like a failed healthcheck).
