# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub: **Security → Report a vulnerability** on this
repository (private vulnerability reporting). Do not open a public issue. You will get an answer within a
week; please give us reasonable time to fix the issue before disclosing it.

## Threat model

forge-rl runs code written by a model that is being optimised to get reward. Treat every agent command as
untrusted. The defences, from outermost to innermost:

| layer | what it does | where |
|---|---|---|
| container per episode | resource limits (CPU, memory, PIDs, optional disk quota), network per task | `env/docker.py` |
| security profile | `standard`: drops unneeded Linux capabilities + `no-new-privileges`; `strict`: the agent also runs as an unprivileged user | `sandbox.security` |
| grading isolation | shared mode: every agent process is killed before the tests run; separate mode: only declared artifacts reach a fresh verifier container | `env/runtime.py` |
| tests hidden until grading | `tests/` and `solution/` are never in the agent's container while it works; validation rejects images that contain them | `tasks/validate.py` |
| reward policy | touching the grader's files or the reference solution zeroes the reward, in training and evaluation alike | `reward.py`, `agent/hacking.py` |
| validation | the oracle must pass every run and doing nothing must score 0 | `forge validate` |

## Limits you should know

* Containers share the host kernel. They are isolation, not a hardened security boundary: run forge-rl on
  a machine (or VM) without secrets, and only with task packages you trust. For stronger isolation, run
  Docker with gVisor (`runsc`) or inside a dedicated VM.
* In shared-verifier mode the tests run in the container the agent modified. With the `standard` profile
  a root agent could, in principle, replace tools the tests rely on (for example `python3`). Use the
  `strict` profile, a non-root `[agent].user`, or a separate verifier for tasks where this matters.
* The reward-hacking rules match command text; obfuscated attempts are caught by the process cleanup and
  verifier isolation, not by the rules.
* `forge` never sends task data anywhere except the model endpoint you configure (a teacher API, if set).
