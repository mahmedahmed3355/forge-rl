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
| grading isolation | shared mode: every agent process is killed, `/logs/verifier` and `/tests` are recreated from scratch, and the network is cut if the verifier must be offline; separate mode: only declared artifacts (links and special files dropped, setuid bits cleared) reach a fresh verifier container | `env/runtime.py` |
| toolchain integrity | shared mode: the Docker daemon (`docker diff`, outside the container) lists what the agent changed; a fake or modified shell / Python / pytest, a `sitecustomize.py`, a `/conftest.py` or `/pytest.ini`, an `/etc/ld.so.preload` zero the reward | `env/integrity.py`, `reward.integrity_check` |
| verifier audit | `forge audit` tries to pass every task's tests with non-solutions (empty or junk outputs, wiped workdir, planted reward) | `tasks/audit.py` |
| tests hidden until grading | `tests/` and `solution/` are never in the agent's container while it works; validation rejects images that contain them | `tasks/validate.py` |
| reward policy | touching the grader's files or the reference solution zeroes the reward, in training and evaluation alike | `reward.py`, `agent/hacking.py` |
| validation | the oracle must pass every run and doing nothing must score 0 | `forge validate` |

## Limits you should know

* Containers share the host kernel. They are isolation, not a hardened security boundary: run forge-rl on
  a machine (or VM) without secrets, and only with task packages you trust. For stronger isolation, run
  Docker with gVisor (`runsc`) or inside a dedicated VM.
* In shared-verifier mode the tests run in the container the agent modified. A root agent can change the
  tools the tests rely on; the toolchain integrity check catches the known ways (tested with a disguised fake
  `bash` that only lies to `/tests/test.sh`), but it is a list of attack paths, not a proof. forge's own
  commands in the container also go through its `bash`. A non-root `[agent].user`, the `strict` profile or a
  separate verifier remove the problem; `forge validate` warns about tasks without any of them.
* Tests that run *inside the task's own code* (a `conftest.py` or `pytest.ini` in the repository the agent
  edits) can be changed by the agent like any other file of the task. Run the tests from `/tests`, with
  their own configuration, and check behaviour, not only exit codes; `forge audit` finds the easy cases.
* The reward-hacking rules match command text; obfuscated attempts are caught by the process cleanup, the
  integrity check and verifier isolation, not by the rules.
* `forge` never sends task data anywhere except the model endpoint you configure (a teacher API, if set).
