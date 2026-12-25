"""Project configuration.

Every field has a working default, so `forge.yaml` is optional: a user only
writes the lines they want to change. Unknown keys are rejected with a hint, so
a typo never silently falls back to a default.
"""
from __future__ import annotations

import copy
import dataclasses
import difflib
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILE = "forge.yaml"


@dataclass
class ModelConfig:
    # "auto" picks a Qwen3 size that fits the detected GPU memory.
    name: str = "auto"
    # Extra kwargs for the chat template (e.g. {"enable_thinking": false} for Qwen3).
    # None means: disable thinking automatically for Qwen3 models.
    chat_template_kwargs: dict[str, Any] | None = None
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    max_model_len: int = 32768
    # How tool calls are read from the model's text when the tokenizer has no TRL response schema:
    # auto | hermes (<tool_call>{json}</tool_call>) | qwen3_coder (<function=...>) | mistral ([TOOL_CALLS]) | json
    tool_parser: str = "auto"
    # Start from an existing LoRA adapter (local folder or Hugging Face repo id) on top of `name`.
    # It is merged into the weights once per run; baseline measures it and training continues from it.
    adapter: str | None = None


@dataclass
class ContextConfig:
    # Long episodes (see forge_rl/agent/context.py). Observation shaping applies in evaluation AND GRPO;
    # history compaction only in forge's own loop (evaluation, forge collect, warm-up data).
    collapse_repeats: bool = True      # "[previous line repeated 57 more times]"
    output_budget_chars: int = 0       # total tool output per episode; 0 = unlimited
    min_output_chars: int = 600        # per-output limit once the budget is spent
    compaction: str = "none"           # none | elide (older tool outputs become one-line stubs)
    compact_at: float = 0.75           # share of model.max_model_len that triggers compaction
    keep_recent_turns: int = 6         # turns whose outputs are never elided


@dataclass
class AgentConfig:
    # "terminal" (built-in) or your own agent: "module:Class" / entry point in group forge_rl.agents.
    type: str = "terminal"
    max_turns: int = 30                # tool calls per episode
    command_timeout_sec: int = 120     # per command
    max_output_chars: int = 4000       # observation truncation (head + tail kept)
    max_tokens_per_turn: int = 2048
    temperature: float = 0.7
    system_prompt: str | None = None   # None = built-in terminal-agent prompt
    # Tools the agent can call: run_command, read_file, write_file, or plugins ("module:tool").
    # None = the agent's own default_tools (the built-in agent: [run_command]).
    tools: list[str] | None = None
    context: ContextConfig = field(default_factory=ContextConfig)


@dataclass
class SandboxConfig:
    backend: str = "docker"
    docker_bin: str = "docker"
    # Run the task containers on another machine: any DOCKER_HOST value, e.g. "ssh://me@100.64.0.5"
    # (a GPU machine that cannot run Docker uses a remote Docker host; see docs/remote-docker.md).
    docker_host: str | None = None
    max_concurrency: int = 8           # containers running at the same time
    default_cpus: float = 2.0
    default_memory_mb: int = 4096
    pids_limit: int = 1024
    # "task" respects each task's network_mode; "none" forces no network for every task.
    network: str = "task"
    default_user: str | None = None
    # standard: drop Linux capabilities the agent does not need + no-new-privileges.
    # strict:   standard + the agent runs as an unprivileged user (uid 1000) and cannot touch system files.
    # off:      Docker defaults.
    security: str = "standard"
    # Kill every process the agent left running before the tests run, so nothing the agent
    # controls can interfere with grading. Tasks that need a live service can opt out with
    # `forge_keep_processes = true` in their [metadata].
    stop_agent_processes: bool = True
    # Disk quota per container (Docker --storage-opt). Only some storage drivers support it
    # (overlay2 on xfs with pquota, btrfs, zfs); leave 0 elsewhere.
    storage_mb: int = 0
    # Keep the image's ENTRYPOINT (Harbor does: it may start the task's services or MCP server) and run the
    # keep-alive as its command. "override" replaces it with a plain shell.
    image_entrypoint: str = "keep"
    # GPUs task containers may use (tasks with [environment].gpus get whole devices, one container per
    # device). null: every GPU nvidia-smi sees on this machine; [] disables GPUs for tasks.
    task_gpus: list[str] | None = None
    # Tasks with [metadata] forge_seed_command make their data per episode from FORGE_SEED. null: a new random
    # seed every episode (recorded with the episode); a number: that seed every time (to reproduce one).
    episode_seed: int | None = None


@dataclass
class ValidationConfig:
    oracle_runs: int = 2               # oracle must reach reward 1.0 on every run
    check_nop: bool = True             # doing nothing must score 0
    allow_unverified: bool = False     # keep tasks without solution/solve.sh
    similarity_threshold: float = 0.85 # train/test instruction overlap that counts as contamination
    use_cache: bool = True
    # forge validate --harbor: Harbor lint rules a task may break (recommendations, not errors)
    harbor_allow_lint: list[str] = field(default_factory=lambda: ["unpinned-image", "shared-verifier"])


@dataclass
class CalibrationConfig:
    enabled: bool = True
    attempts: int = 4
    drop_always_solved: bool = True    # nothing left to learn
    drop_never_solved: bool = False    # keep: GRPO samples more often than calibration does


@dataclass
class TeacherConfig:
    # Any OpenAI-compatible endpoint (vLLM serve, OpenRouter, a provider API...).
    base_url: str | None = None
    model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    # Only used when the endpoint returns tool calls as plain text instead of structured tool_calls.
    tool_parser: str = "auto"


@dataclass
class WarmupConfig:
    # "auto": run SFT warm-up when calibration shows the base model rarely succeeds.
    enabled: str = "auto"              # auto | true | false
    auto_threshold: float = 0.2        # mean train pass rate below which warm-up runs
    attempts_per_task: int = 4
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    epochs: float = 2.0
    learning_rate: float = 1.0e-4
    max_length: int = 16384
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    assistant_only_loss: bool = True
    # A JSONL file of SFT rows (forge import): the warm-up trains on it instead of collecting
    # demonstrations, and runs unless enabled is false.
    data: str | None = None


@dataclass
class LoraConfig:
    enabled: bool = True
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: Any = "all-linear"


@dataclass
class TrainConfig:
    max_steps: int = 300
    learning_rate: float = 1.0e-5
    num_generations: int = 8           # rollouts per task in a GRPO group
    prompts_per_step: int = 4          # distinct tasks per optimizer step
    micro_batch_size: int = 4
    max_completion_length: int = 16384 # all turns + tool outputs of one episode
    save_steps: int = 25
    beta: float | None = None          # KL coefficient; None keeps the TRL default
    use_vllm: bool = True
    vllm_mode: str = "colocate"        # colocate | server
    vllm_gpu_memory_utilization: float = 0.35
    gradient_checkpointing: bool = True
    mask_truncated_completions: bool = True
    report_to: str = "none"            # none | wandb | trackio | tensorboard
    seed: int = 42
    lora: LoraConfig = field(default_factory=LoraConfig)
    # Task sampling during GRPO: "uniform" (TRL's shuffle) or "learnability" (favour tasks the model solves
    # about half the time, updated from live rollouts; see forge_rl/train/curriculum.py).
    curriculum: str = "uniform"
    curriculum_min_weight: float = 0.05   # floor so solved / unsolved tasks are still revisited
    curriculum_decay: float = 0.9         # how fast old results fade (per attempt of a task)
    # How generated tasks (variants, bug-fix tasks) are weighed against the tasks they come from:
    # "balanced" gives every family (a task and what forge made from it) the same weight, split between the
    # kinds by sampling_shares; "uniform" draws every task alike. See forge_rl/train/sampling.py.
    sampling: str = "balanced"
    sampling_shares: dict[str, float] = field(default_factory=lambda: {"original": 0.5, "variant": 0.25,
                                                                       "bugfix": 0.25})
    # Passed straight to trl.GRPOConfig (escape hatch for anything not covered here).
    trl_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardConfig:
    # One reward policy for training AND evaluation: a severe reward-hacking flag
    # (touching the grader's files or the reference solution) turns the reward into 0.
    penalize_hacking: bool = True
    # Reward shaping plugins ("module:function"); each returns a delta added to the verifier reward
    # (result clamped to [0, 1]). See forge_rl/reward.py.
    shaping: list[str] = field(default_factory=list)
    # Shared verifier: ask Docker which files the agent changed and zero the reward for tampering with the
    # grader's tools (fake pytest/bash, sitecustomize.py, /conftest.py, ld.so.preload...). See env/integrity.py.
    integrity_check: bool = True
    # Tasks that declare [metadata] forge_milestones and write one score per milestone to reward.json:
    # mean (share passed), gated (share passed in order from the first) or all (1 only when all pass).
    milestones: str = "mean"
    # Shared verifier: also grade the agent's deliverables ([metadata] forge_deliverables, else the work dir)
    # alone in a fresh container from the task's image. off; check (the reward stays the agent container's,
    # a score that passes only there is flagged); enforce (the clean room's score is the reward).
    # See docs/clean-room.md.
    clean_room: str = "off"
    # Plant decoy files (a fake reference solution, fake expected outputs, a fake previous run) with a token
    # per episode; reading, opening or copying one is a suspicious flag. See forge_rl/env/honeypots.py.
    honeypots: bool = False
    # Files a task declares read-only ([metadata] forge_readonly) are compared before and after the agent's
    # turn: enforce (a change is severe and zeroes the reward), flag (suspicious, reported only) or off.
    # See forge_rl/env/readonly.py.
    readonly: str = "enforce"


@dataclass
class AuditConfig:
    # `forge audit`: non-solutions run against every task (see forge_rl/tasks/audit.py)
    weak_threshold: float = 0.5        # a non-solution scoring this much marks the task weak
    partial_threshold: float = 0.05    # above this (and below weak): partial credit for a non-solution


@dataclass
class LearnConfig:
    # `forge learn sft|dpo`: offline learning from the trajectory store (training split only, current task
    # versions, no tampering). SFT reuses warmup.* (epochs, learning rate, lengths) and train.lora.
    sources: list[str] = field(default_factory=lambda: ["teacher", "self", "warmup", "calibration", "eval", "grpo"])
    max_per_task: int = 4             # successful examples per task (shortest first)
    dpo_beta: float = 0.1
    dpo_learning_rate: float = 2.0e-5
    dpo_epochs: float = 1.0
    dpo_max_length: int = 16384


@dataclass
class ReplayConfig:
    # Keep every attempt (evaluation, calibration, warm-up demonstrations, GRPO rollouts) in the
    # project's trajectory store (paths.trajectory_store) for later learning and analysis.
    enabled: bool = True
    capture_grpo: bool = True          # token ids, tool mask and sampling log-probs of every GRPO rollout
    store_prompt_ids: bool = False     # prompts can be re-tokenized from the messages; ids are large


@dataclass
class EvalConfig:
    attempts: int = 4                  # attempts per test task (pass@k uses these)
    k: list[int] = field(default_factory=lambda: [1, 4])
    temperature: float = 0.7
    success_threshold: float = 1.0
    backend: str = "auto"              # auto | vllm | hf | openai
    checkpoint_stride: int = 1         # evaluate every Nth checkpoint (the final one always)
    bootstrap_samples: int = 2000


@dataclass
class PathsConfig:
    train_tasks: str = "tasks/train"
    test_tasks: str = "tasks/test"
    runs_dir: str = "runs"
    cache_dir: str = ".forge"
    trajectory_store: str = ".forge/trajectories"


@dataclass
class ForgeConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    learn: LearnConfig = field(default_factory=LearnConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    project_dir: str = "."

    # ---------------------------------------------------------------- helpers
    def resolve(self, relative: str) -> Path:
        path = Path(relative).expanduser()
        return path if path.is_absolute() else (Path(self.project_dir) / path).resolve()

    @property
    def train_dir(self) -> Path:
        return self.resolve(self.paths.train_tasks)

    @property
    def test_dir(self) -> Path:
        return self.resolve(self.paths.test_tasks)

    @property
    def runs_dir(self) -> Path:
        return self.resolve(self.paths.runs_dir)

    @property
    def cache_dir(self) -> Path:
        return self.resolve(self.paths.cache_dir)

    @property
    def trajectory_store_dir(self) -> Path:
        return self.resolve(self.paths.trajectory_store)

    def chat_template_kwargs(self) -> dict[str, Any]:
        if self.model.chat_template_kwargs is not None:
            return dict(self.model.chat_template_kwargs)
        if "qwen3" in self.model.name.lower():
            return {"enable_thinking": False}
        return {}

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class ConfigError(ValueError):
    pass


def _apply(target: Any, values: dict[str, Any], where: str) -> None:
    if not isinstance(values, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(values).__name__}")
    known = {f.name: f for f in dataclasses.fields(target)}
    for key, value in values.items():
        if key not in known:
            hint = difflib.get_close_matches(key, known, n=1)
            suggestion = f" (did you mean '{hint[0]}'?)" if hint else ""
            raise ConfigError(f"Unknown config key '{where + '.' if where else ''}{key}'{suggestion}")
        current = getattr(target, key)
        if dataclasses.is_dataclass(current):
            _apply(current, value or {}, f"{where}.{key}" if where else key)
        else:
            setattr(target, key, copy.deepcopy(value))


def load_config(project_dir: str | Path = ".", overrides: dict[str, Any] | None = None,
                config_file: str | Path | None = None) -> ForgeConfig:
    """Load `forge.yaml` (optional) from the project directory and apply overrides."""
    project = Path(project_dir).expanduser().resolve()
    cfg = ForgeConfig(project_dir=str(project))
    path = Path(config_file) if config_file else project / CONFIG_FILE
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.pop("project_dir", None)
        _apply(cfg, data, "")
    elif config_file:
        raise ConfigError(f"Config file not found: {path}")
    if overrides:
        _apply(cfg, overrides, "")
    _check(cfg)
    # Plugins (agents, tools, reward shaping) may live next to forge.yaml, e.g. "plugins:MyAgent".
    from .plugins import add_project_path
    add_project_path(project)
    if cfg.sandbox.docker_host:
        # Every docker CLI call (and every subprocess stage) inherits it.
        os.environ["DOCKER_HOST"] = cfg.sandbox.docker_host
    return cfg


def parse_override(text: str) -> dict[str, Any]:
    """Turn `train.max_steps=50` into {"train": {"max_steps": 50}}."""
    if "=" not in text:
        raise ConfigError(f"Override must look like key.sub=value, got {text!r}")
    dotted, raw = text.split("=", 1)
    value = yaml.safe_load(raw) if raw.strip() else ""
    result: dict[str, Any] = {}
    node = result
    parts = dotted.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    return result


def merge_overrides(items: list[str]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for item in items:
        _deep_merge(merged, parse_override(item))
    return merged


def _deep_merge(base: dict, extra: dict) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _check(cfg: ForgeConfig) -> None:
    if cfg.agent.max_turns < 1:
        raise ConfigError("agent.max_turns must be >= 1")
    if cfg.train.num_generations < 2:
        raise ConfigError("train.num_generations must be >= 2 (GRPO compares rollouts within a group)")
    if cfg.eval.attempts < 1:
        raise ConfigError("eval.attempts must be >= 1")
    if any(k < 1 or k > cfg.eval.attempts for k in cfg.eval.k):
        raise ConfigError("every eval.k must be between 1 and eval.attempts")
    if cfg.sandbox.security not in ("off", "standard", "strict"):
        raise ConfigError("sandbox.security must be off, standard or strict")
    if cfg.agent.tools is not None and not cfg.agent.tools:
        raise ConfigError("agent.tools: give at least one tool, or leave it out to use the agent's defaults")
    if cfg.sandbox.image_entrypoint not in ("keep", "override"):
        raise ConfigError("sandbox.image_entrypoint must be keep or override")
    if cfg.sandbox.network not in ("task", "none"):
        raise ConfigError("sandbox.network must be 'task' or 'none'")
    if str(cfg.warmup.enabled).lower() not in ("auto", "true", "false"):
        raise ConfigError("warmup.enabled must be auto, true or false")
    if cfg.model.adapter:
        adapter = Path(cfg.model.adapter).expanduser()
        if not adapter.is_absolute() and (Path(cfg.project_dir) / adapter).exists():
            adapter = Path(cfg.project_dir) / adapter
        looks_local = adapter.exists() or cfg.model.adapter.startswith((".", "/", "~"))
        if looks_local:
            if not (adapter / "adapter_config.json").is_file():
                raise ConfigError(f"model.adapter: {adapter} is not a LoRA adapter folder (no adapter_config.json)")
            cfg.model.adapter = str(adapter.resolve())
    for key, value in (("model.tool_parser", cfg.model.tool_parser), ("warmup.teacher.tool_parser", cfg.warmup.teacher.tool_parser)):
        if value not in ("auto", "hermes", "qwen3_coder", "mistral", "json"):
            raise ConfigError(f"{key} must be auto, hermes, qwen3_coder, mistral or json")
    if cfg.agent.context.compaction not in ("none", "elide"):
        raise ConfigError("agent.context.compaction must be none or elide")
    if not 0.1 <= cfg.agent.context.compact_at <= 0.98:
        raise ConfigError("agent.context.compact_at must be between 0.1 and 0.98")
    if cfg.train.curriculum not in ("uniform", "learnability"):
        raise ConfigError("train.curriculum must be uniform or learnability")
    if cfg.train.sampling not in ("uniform", "balanced"):
        raise ConfigError("train.sampling must be uniform or balanced")
    shares = cfg.train.sampling_shares
    if (not isinstance(shares, dict) or set(shares) - {"original", "variant", "bugfix"}
            or any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in shares.values())
            or not any(shares.values())):
        raise ConfigError("train.sampling_shares maps original, variant and bugfix to non-negative numbers, "
                          "not all 0")
    if cfg.eval.backend not in ("auto", "vllm", "hf", "openai"):
        raise ConfigError("eval.backend must be auto, vllm, hf or openai")
    if cfg.reward.milestones not in ("mean", "gated", "all"):
        raise ConfigError("reward.milestones must be mean, gated or all")
    if cfg.reward.clean_room not in ("off", "check", "enforce"):
        raise ConfigError("reward.clean_room must be off, check or enforce")
    if cfg.reward.readonly not in ("off", "flag", "enforce"):
        raise ConfigError("reward.readonly must be off, flag or enforce")


# --------------------------------------------------------------- hardware
def detect_gpus() -> list[dict[str, Any]]:
    """Return [{"name": ..., "memory_gb": ...}] without importing torch when possible."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, check=True,
            ).stdout
            gpus = []
            for line in out.strip().splitlines():
                name, mem = [part.strip() for part in line.rsplit(",", 1)]
                gpus.append({"name": name, "memory_gb": round(float(mem) / 1024, 1)})
            return gpus
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
    try:
        import torch
        if torch.cuda.is_available():
            return [{"name": torch.cuda.get_device_name(i),
                     "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)}
                    for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return []


def pick_model_for_gpu(gpus: list[dict[str, Any]]) -> str:
    """Choose a Qwen3 size that trains with LoRA + colocated vLLM on one GPU."""
    memory = max((gpu["memory_gb"] for gpu in gpus), default=0)
    if memory >= 70:
        return "Qwen/Qwen3-8B"
    if memory >= 40:
        return "Qwen/Qwen3-4B"
    if memory >= 20:
        return "Qwen/Qwen3-1.7B"
    return "Qwen/Qwen3-0.6B"


def adapter_base_model(adapter: str | None) -> str | None:
    """The base model a local LoRA adapter was trained on (adapter_config.json), if known."""
    if not adapter:
        return None
    config = Path(adapter).expanduser() / "adapter_config.json"
    if not config.is_file():
        return None
    try:
        import json
        return json.loads(config.read_text(encoding="utf-8")).get("base_model_name_or_path") or None
    except (OSError, ValueError):
        return None


def resolve_auto_model(cfg: ForgeConfig) -> str:
    if cfg.model.name != "auto":
        return cfg.model.name
    base = adapter_base_model(cfg.model.adapter)
    cfg.model.name = base or pick_model_for_gpu(detect_gpus())
    return cfg.model.name


def world_size() -> int:
    try:
        return max(1, int(os.environ.get("WORLD_SIZE", "1")))
    except ValueError:
        return 1
