# Harbor compatibility

forge-rl reads Harbor task folders with its own loader and runs them with its own Docker runtime; it does
not depend on the `harbor` package. The table lists what is supported. Anything unsupported is reported as
*invalid* by `forge validate` with the reason, never silently run in a different way.

The contract is checked in CI: `tests/test_harbor_contract.py` parses every example task with Harbor's own
models and linter and asserts both sides read the same timeouts, users, network mode, working directory,
memory, verifier mode and artifacts.

| Harbor feature | status |
|---|---|
| `task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/test.sh`, `solution/solve.sh` | supported |
| `/logs/verifier/reward.txt` and `reward.json` (JSON wins, `reward` key or mean) | supported |
| `[environment]` `docker_image`, `workdir`, `cpus`, `memory_mb` (and legacy `memory`), `env` with `${VAR}` / `${VAR:-default}` | supported |
| image `ENTRYPOINT` | kept, like Harbor: the keep-alive becomes its command, so an entrypoint that starts services (or an MCP server) runs; `sandbox.image_entrypoint: override` replaces it |
| `[environment].gpus` | supported: whole GPUs per container from `sandbox.task_gpus` (default: every local GPU), one container per device; tasks needing more GPUs than available are *unverified*, not failed. `gpu_types` is recorded, not enforced |
| `[environment].healthcheck` (`command`, `interval_sec`, `timeout_sec`, `start_period_sec`, `start_interval_sec`, `retries`) | supported: runs after start, before the agent; `retries` consecutive failures fail the environment. Processes alive at that point belong to the environment and survive the stray-process sweep |
| `[[environment.mcp_servers]]` (`streamable-http`, `stdio`) | supported through the agent tools `mcp_list_tools` / `mcp_call_tool`, which run forge's MCP client inside the container (needs `python3` in the image). Legacy `sse` transport: not yet |
| `network_mode` `no-network` / `public`; legacy `allow_internet` | supported |
| `network_mode = "allowlist"` + `allowed_hosts` | fails closed: runs with **no** network (forge has no egress proxy yet); `forge validate` warns when hosts are listed |
| `[agent]` `timeout_sec`, `user`, `network_mode` / `allowed_hosts` (phase override) | supported |
| `[verifier]` `timeout_sec`, `user`, `env`, `network_mode` (phase override) | supported: a shared-mode verifier that must be offline after a networked agent gets the container disconnected first |
| `[verifier.environment]` `network_mode`, `cpus`, `memory_mb`, `gpus` | supported for the separate verifier container |
| `[verifier].environment_mode = "separate"` with top-level `artifacts` | supported: artifacts are copied out, the agent container is removed, tests run in a fresh container |
| separate verifier image: `tests/Dockerfile` or `[verifier.environment].docker_image` | supported (tests bundled in the image) |
| `[solution].env` | supported |
| `[metadata]` `category`, `difficulty`, `tags` | used for reports |
| Terminal-Bench 1.x `task.yaml` | not read directly: convert with `harbor tasks migrate` |
| `environment/docker-compose.yaml`, artifacts from compose services | not yet |
| multi-step tasks (`steps/`) | not yet |
| Windows containers | not yet |
| remote sandboxes (Daytona, Modal, E2B, ...) | not yet (Docker on the training machine) |
| `skills_dir`, `[[verifier.collect]]`, `storage_mb` per task | ignored (`sandbox.storage_mb` sets a quota for every container) |

Harbor's linter also recommends pinning base images to a digest (`unpinned-image`) and using a separate
verifier (`shared-verifier`). The examples keep readable tags and show both verifier modes; for real
training sets, follow both recommendations.

## Checking your own tasks with Harbor

```bash
pip install "terminal-forge-rl[harbor]"
forge validate --harbor          # Harbor reads and lints every task like forge
forge validate --harbor-run      # and Harbor's harness runs its oracle and nop agents (slow)
```

`--harbor` adds checks to the validation report: Harbor's own task model and forge's loader must agree on
timeouts, users, working directory, network, memory, verifier mode and artifacts, and Harbor's linter may
find only the rules in `validation.harbor_allow_lint` (default: `unpinned-image` and `shared-verifier`,
which are recommendations). `--harbor-run` also runs `harbor run -a oracle` and `-a nop` on each task: the
oracle must score 1 and nop 0 on every milestone the task still asks for (on the reward, without
milestones). A failed check makes the task invalid, so CI catches a task that would score differently under
Harbor. With both passing, anyone can run their own Harbor agent on the tasks
(`harbor run -p <task> -a <agent> -m <model>`) and get the per-milestone scores forge would give, without
forge's extra integrity checks (clean room, honeypots, process and file checks).

Harbor's local Docker environment refuses `network_mode = "no-network"` on hosts where it cannot enforce
it; on such a host `--harbor-run` reports that error. GitHub's runners enforce it.
