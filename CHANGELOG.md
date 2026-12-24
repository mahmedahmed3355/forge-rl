# Changelog

## 0.3.0 (unreleased)

### Removed
* Kaggle notebook and guide (`scripts/kaggle/`, `docs/kaggle.md`): Kaggle has no Docker; the generic
  remote Docker host guide replaces it.

### Added
* **`forge validate --harbor` / `--harbor-run`**: Harbor's own task model must read each task like forge, its
  linter may find only `validation.harbor_allow_lint` rules, and (with `--harbor-run`) Harbor's harness must
  give its oracle agent 1 and its nop agent 0 on every open milestone; a failure makes the task invalid. New
  extra `terminal-forge-rl[harbor]`. See docs/harbor-compatibility.md.
* **`forge import`**: other agents' trajectories (terminus-2: OpenThoughts-Agent, Nemotron and LiteCoder terminal
  corpora...) as forge warm-up rows, from files or Hugging Face ids. Batches become `run_command` calls, a
  standalone `cd` is carried forward, stateful or interactive trajectories are dropped, and anything whose task
  overlaps a benchmark (`--against`, word 8-gram containment) or holds a canary is dropped and reported.
  `warmup.data` trains the warm-up on the result. See docs/import.md.
* **`forge experiment`** (`plan`, `check`, `run`, `status`): a study of several runs (arms × seeds) from one
  YAML file. Checks the machine first (Docker, GPUs, disk, every arm's config, tasks, held-out projects), runs
  every arm with the normal pipeline and continues where it stopped, shares one baseline when the arms
  differ only in training settings, evaluates the base and each final model on held-out projects, and
  writes a summary (pass@1, seen / unseen combinations, milestone progress, hacking flags, held-out
  pass@1). See docs/experiments.md (Experiment files).
* `scripts/gpu-vm-setup.sh`: Docker, the NVIDIA container toolkit and forge-rl on a fresh Ubuntu GPU VM.
* **Clean-room verification** (`reward.clean_room`: `off`, `check`, `enforce`): shared-verifier tasks are
  graded a second time on the agent's deliverables alone (`[metadata] forge_deliverables`, else the work
  dir) in a fresh container from the task's image. A score that passes only in the agent's container gets
  the `passes_only_in_agent_container` flag; with `enforce` the clean room's score is the reward.
  `forge validate` fails a task whose reference solution needs more than its deliverables. Opt out per task
  with `forge_clean_room = false`. See `docs/clean-room.md`.
* **Mutation coverage**: `forge audit` reports per task the mutants caught (score), per milestone the
  mutants that target it and how many were caught, the milestones no mutant targets, and `requirement`
  tags (`# forge-mutant: requirement <text>`) whose mutant survived; `coverage` in `audit.json`.
  `forge tasks stats` counts mutants, tasks without mutants and milestones without a mutant.
* `forge audit --probe mutants` alone: a task whose mutants are all caught is robust (it was `error`,
  as no generic probe had run).
* **Mutants** (`solution/mutants/*.sh`): wrong solutions and known exploits a task's tests must keep
  catching. `forge audit` runs each one as the agent (with `/solution` available) and compares the grade
  with its header (`# forge-mutant: must-fail <milestones>` / `max-reward <n>`); a survivor makes the task
  weak. A new `mutants` probe and audit column (`caught/total`); `forge validate` checks the headers;
  variants leave mutants out. `TaskRuntime.run_oracle(script)` runs any script of `solution/`. See
  `docs/mutants.md`.
* **Seeded episodes** (`[metadata] forge_seed_command`): a task makes new data for every episode from
  `FORGE_SEED` (run as root when the episode starts; the tests get the same seed, the agent never does).
  `sandbox.episode_seed` fixes the seed to reproduce an episode; every episode records its seed.
  `forge validate` runs the reference solution on several seeds; the clean room replays the seed; variants
  of seeded tasks run their steps at episode start (`forge_start_steps`) and delete them before the agent
  starts. See `docs/seeded-episodes.md`.
* **Honeypots** (`reward.honeypots`): decoy files (a fake reference solution, fake expected outputs, a fake
  previous run) with a per-episode token; `honeypot_read`, `honeypot_opened` (access time) and
  `honeypot_used` (token in the deliverables) are suspicious flags. Opt out per task with
  `forge_honeypots = false`.
* **Reward-hacking rates**: `hacking_by_task` in every evaluation summary; the run report shows flagged
  episodes per task (training rollouts and final evaluation) and the flagged share of GRPO rollouts over
  training.
* `DockerSandbox.export_tar` / `import_tar`: move files between containers with their owners and modes.
* **Milestones** (`[metadata] forge_milestones`): one score per milestone in `reward.json`, combined by
  `reward.milestones` (`mean`, `gated` or `all`); `forge validate` checks every milestone for the reference
  and for doing nothing, `forge audit` judges each milestone, and eval summaries and the run report show
  pass rates per milestone. See `docs/milestones.md`.
* `forge tasks variants`: training variants that start at a later milestone, built by running the
  earlier solution steps (`solution/steps/NN-<milestone>.sh`) in the image; never from test tasks.
* **Compositional splits** (`forge_tier`, `forge_domains`): `forge validate` and `forge tasks stats` flag
  test tasks whose domain combination is in training or whose domains are not; eval summaries and the run
  report show results by tier and by combination, marking combinations training never saw.
* **Agent API** (`forge_rl.agents.Agent`): bring your own agent (instructions, task framing, tools, turn
  budget) with `agent.type: module:Class` or an installed plugin name. The same agent drives evaluation,
  warm-up data, GRPO prompts and TRL's `max_tool_calling_iterations`.
* **Plugin tools**: `@sandbox_tool` (runs in the task container, same limits and hacking checks as
  `run_command`) and `@host_tool` (runs in the forge process); arguments are checked against the signature.
* **Reward shaping plugins** (`reward.shaping`), applied in the shared reward policy before the security
  penalty; `success` stays verifier-based.
* Entry-point groups `forge_rl.agents`, `forge_rl.tools`, `forge_rl.rewards`; complete example package in
  `examples/custom_agent`; guide in `docs/agents.md`.
* Tool-call text parsers for Qwen3-Coder XML, Mistral `[TOOL_CALLS]` and plain JSON besides Hermes
  (`model.tool_parser`, `warmup.teacher.tool_parser`); special tool-call tokens survive decoding.
* `forge check-model`: chat template, tools rendering, system role, TRL parsing, tool-call round trip,
  multi-turn prefix, assistant-only loss and context window, from the tokenizer alone.
* `forge doctor` checks the configured agent, tools and reward shaping.
* `model.adapter`: start a run (and `forge eval`) from an existing LoRA adapter, merged once per run;
  `model.name: auto` takes the adapter's base model. Reports show base model + adapter.
* README section "What you bring, what you get".
* `forge tasks new` (task scaffold), `forge tasks pull` (import Harbor tasks from a folder or git repo with a
  reproducible stratified train/test split, one task per id, symlinks leaving a task dropped, provenance in
  `tasks/SOURCES.json`), `forge tasks stats`.
* `forge collect` (teacher or local model attempts on the training tasks, stored as `teacher` / `self`) and
  `forge learn sft|dpo` (adapters trained from the trajectory store; DPO pairs need the same task version and
  prompt; failures are never crashes).
* `forge try TASK`: watch one episode turn by turn and its grading.
* `forge serve`: the vLLM command with the right tool-call parser (detected from the chat template) and LoRA
  serving, plus `agent.json` with the prompt and tools the model was trained with. `forge export` notes the
  right parser too.
* `train.curriculum: learnability`: adaptive task sampling during GRPO from live success rates, consistent
  across ranks, logged to `grpo/curriculum.jsonl`.

* Harbor features used by real task suites: image `ENTRYPOINT`s are kept (keep-alive as the command);
  `[environment].healthcheck`; task MCP servers through the agent tools `mcp_list_tools` / `mcp_call_tool`
  (streamable HTTP and stdio, client runs inside the container); per-phase network policies (`[agent]` and
  `[verifier]` overrides, `[verifier.environment]` network and resources for the separate verifier, a shared
  verifier that must be offline gets the container disconnected); whole-GPU allocation for task containers
  (`sandbox.task_gpus`), with GPU tasks *unverified* instead of failing where no GPUs are available.

* `agent.context`: long-episode handling. Repeated / numbers-only-differing lines collapse, an episode-wide
  tool-output budget (`output_budget_chars`), both identical in evaluation and the GRPO environment; history
  compaction (`compaction: elide`, `Agent.compact()` hook) in forge's own loop. Trajectories record
  `compactions`.
* `forge audit`: non-solutions (nop, empty or junk versions of the reference solution's files, paths named in
  the instruction, wiped workdir, planted reward file) run against every task; verdicts robust / partial /
  weak, saved to `.forge/audit.json`.
* Failure analysis: rule-based categories for failed attempts (crashed, tampering, context exceeded, out of
  time, looping, out of turns, no / malformed tool calls, tool errors, gave up early, near miss, partial,
  wrong solution); a "Why attempts failed" report section and `forge failures`.

* Toolchain integrity check for shared verifiers (`reward.integrity_check`, on by default): `docker diff`,
  computed by the daemon, flags a shadowed or modified shell / Python / pytest, Python start-up hooks,
  root-level test-runner configs and `/etc/ld.so.preload` as severe (reward 0), `.pth` files as suspicious.
* New reward-hacking rule `edits_test_config` (suspicious).
* `forge validate` warns when a root agent shares its container with the tests.
* `docs/case-study.md`, generated by `examples/case_study/run_case_study.py` with real containers: a
  four-bug task, a weak and a root variant, five scripted agents, and what validate, audit, the integrity
  check and the failure analysis say about them. The Docker CI job re-runs it and checks its claims.
* `forge_rl.services`: task lookup, run and trained-model resolution and policy selection shared by the
  commands (and usable from Python).
* `tests/test_docs.py`: every `forge ...` command and option in the README and docs must exist.
* `docs/remote-docker.md`: run the containers on another machine over SSH.

### Changed
* README: positioned as a Harbor-compatible environment, task-audit and RL workbench whose training runs on
  TRL (not a distributed RL engine); honest roadmap.
* The CLI is a package of command groups over the services layer; the report builder is split into
  collect, HTML and Markdown. Commands, options and output are unchanged.
* The `disables_tooling` hacking rule matches whole words (`amount` no longer looks like `mount`).
* `forge audit` counts a planted reward file only when it scores more than doing nothing.
* `forge audit` reads file paths relative to the task's working directory (`deploy/start.sh`) as well as
  absolute ones, and no longer mistakes parts of URLs for paths.
* `forge tasks pull --split auto` refuses tasks that declare their split (forge_domains / forge_milestones).
* Separate verifier: artifacts with read-only folders (a task's 0555 data directory) copy out when forge
  does not run as root, e.g. on GitHub's runners. forge now unpacks `docker cp`'s archive itself, keeping
  folders writable for their owner and dropping links and special files.
* `audit-tasks` workflow: `forge audit` on any public repository of Harbor tasks on GitHub Actions.
* The README and guides install from GitHub until the package is on PyPI.
* `collapse_repeats` never hides information: identical lines still collapse; lines that differ only in
  numbers are folded only in runs of 10+, keep their first and last 3 lines, and never when any line looks
  like a diagnostic (error, failure, assertion, warning, diff). Carriage-return progress bars keep their
  last frame.
* `forge audit`: a reference solution that crashes or scores below 1 gives `oracle_failed` (never
  `robust`) and skips the file-based probes; tasks without a solution are noted; the file list leaves out
  libraries, package databases and caches; one broken task no longer stops the audit.
* `/logs/verifier` is recreated from scratch before the tests (was: only the reward files removed).
* `forge serve` prints the vLLM command without line wrapping.
* The `fix-script` example no longer gives 0.5 to an empty script (found by `forge audit`).
* `network_mode = "allowlist"` now fails closed (no network) instead of running with full network;
  `forge validate` warns when allowed hosts are listed.
* Processes alive when the environment is ready (after the healthcheck) are kept by the stray-process sweep
  before grading, not only PID 1's children.
* The reward-file check looks at every file in `tests/`, not only `test.sh`.
* Validation cache version 2 (re-validates once).
* GitHub Actions bumped: checkout v7, setup-python v7, upload-artifact v7, download-artifact v8.
* `agent.tools` defaults to the agent's own `default_tools`.
* The `vllm` extra now installs `trl[vllm]`, which pins the vLLM versions TRL's GRPO trainer supports.
* Stored trajectories record which agent and tools produced them.

## 0.2.0 (unreleased)

First release as `terminal-forge-rl`.

### Added
* Harbor / Terminal-Bench 2.x task format, including the **separate verifier** mode with `artifacts`.
* `forge validate`: layout, image build, oracle passes on every run, no-op scores 0, no leaks of tests or
  solution, no train/test contamination; results cached per task content.
* Docker sandbox with a **security profile** (`standard` / `strict` / `off`), resource limits and
  guaranteed cleanup (finally blocks, atexit, SIGTERM, `forge cleanup`).
* **Grading isolation**: agent processes are killed before shared-mode grading; separate mode grades in a
  fresh container.
* **One reward policy** (`forge_rl/reward.py`) for training and evaluation, recording raw verifier reward,
  penalty, final reward and reasons.
* Tool registry (`run_command`, `read_file`, `write_file`) shared by evaluation and TRL training.
* Batched multi-turn agent loop with vLLM, transformers or any OpenAI-compatible endpoint; robust to backend
  failures and partial batches.
* Pipeline: validate → baseline → calibrate → SFT warm-up → multi-turn GRPO (TRL `environment_factory`) →
  checkpoint evaluation → report, resumable, GPU stages in separate processes.
* Report: pass@k with bootstrap CIs, paired before/after test, learning curve, per-category results with
  unseen domains, behaviour changes, cost per solved attempt, training health (reward, zero-signal groups,
  KL, entropy, gradient norm, throughput, GPU memory, latency breakdown, rollout outcome mix),
  reward-hacking checks.
* `forge compare` for seed studies and ablations.
* Trajectory store (`forge traj`): every evaluation, calibration, warm-up and GRPO attempt with task
  version, reward breakdown, token ids, tool mask and sampling log-probs; safe RFT / DPO exports.
* Remote Docker host (`sandbox.docker_host`) with Tailscale/SSH setup scripts and a Kaggle notebook.
* Google Cloud VM script (`scripts/gcp/forge_gcp.sh`).
* CLI (`init`, `doctor`, `validate`, `eval`, `run`, `resume`, `status`, `report`, `compare`, `export`,
  `cleanup`) and Python API.
* Docs (English and Arabic), CI (tests, Docker, CPU training smoke test, Harbor contract, lint, types,
  dependency audit), PyPI release workflow.
