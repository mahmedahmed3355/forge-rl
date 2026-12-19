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
| `[environment]` `docker_image`, `workdir`, `cpus`, `memory_mb` (and legacy `memory`), `gpus`, `env` with `${VAR}` / `${VAR:-default}` | supported |
| `network_mode` `no-network` / `public`; legacy `allow_internet` | supported (`allowlist` runs as `public`) |
| `[agent]` `timeout_sec`, `user` | supported |
| `[verifier]` `timeout_sec`, `user`, `env` | supported |
| `[verifier].environment_mode = "separate"` with top-level `artifacts` | supported: artifacts are copied out, the agent container is removed, tests run in a fresh container |
| separate verifier image: `tests/Dockerfile` or `[verifier.environment].docker_image` | supported (tests bundled in the image) |
| `[solution].env` | supported |
| `[metadata]` `category`, `difficulty`, `tags` | used for reports |
| Terminal-Bench 1.x `task.yaml` | not read directly: convert with `harbor tasks migrate` |
| `environment/docker-compose.yaml`, artifacts from compose services | not yet |
| multi-step tasks (`steps/`) | not yet |
| task-level MCP servers | not yet |
| Windows containers | not yet |
| remote sandboxes (Daytona, Modal, E2B, ...) | not yet (Docker on the training machine) |
| `[environment].healthcheck`, `skills_dir`, `[[verifier.collect]]` | ignored |

Harbor's linter also recommends pinning base images to a digest (`unpinned-image`) and using a separate
verifier (`shared-verifier`). The examples keep readable tags and show both verifier modes; for real
training sets, follow both recommendations.
