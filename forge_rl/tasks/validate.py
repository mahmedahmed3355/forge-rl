"""`forge validate`: prove that every task is gradeable before it is used.

A task is only trusted for training or evaluation when:

* its folder follows the Harbor contract (and uses only supported features),
* its environment image builds,
* the oracle solution scores 1.0 on every run (the grader can say "yes"),
* doing nothing scores 0 (the grader can say "no" — otherwise RL learns to idle),
* tests and the solution are not baked into the image the agent sees,
* it does not duplicate or near-duplicate a task in the other split.

Results are cached per task content hash, so re-running is cheap.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import ForgeConfig
from ..env.docker import ImageCache, SandboxError
from ..env.runtime import SandboxFactory, TaskRuntime, deliverables
from .loader import LoadError, load_split
from .model import Task

PASS, FAIL, WARN, SKIP = "pass", "fail", "warn", "skip"
VALID, INVALID, UNVERIFIED = "valid", "invalid", "unverified"
CHECK_VERSION = 4          # 4: clean room; 3: milestones; 2: image entrypoints kept, healthchecks, per-phase network


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    duration_sec: float = 0.0


@dataclass
class TaskValidation:
    task_id: str
    split: str
    path: str
    category: str = "general"
    difficulty: str = "unknown"
    status: str = INVALID
    checks: list[Check] = field(default_factory=list)
    oracle_rewards: list[float] = field(default_factory=list)
    nop_reward: float | None = None
    oracle_duration_sec: float | None = None
    content_hash: str = ""
    cached: bool = False

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == FAIL]

    @property
    def warnings(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.status == WARN]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = self.reasons
        data["warnings"] = self.warnings
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskValidation:
        data = dict(data)
        data.pop("reasons", None)
        data.pop("warnings", None)
        data["checks"] = [Check(**c) for c in data.get("checks", [])]
        return cls(**data)


@dataclass
class ValidationReport:
    tasks: list[TaskValidation]
    load_errors: list[dict[str, str]]
    created_at: float = field(default_factory=time.time)

    def valid_ids(self, split: str) -> list[str]:
        return [t.task_id for t in self.tasks if t.split == split and t.status == VALID]

    def usable_ids(self, split: str, allow_unverified: bool) -> list[str]:
        ok = {VALID, UNVERIFIED} if allow_unverified else {VALID}
        return [t.task_id for t in self.tasks if t.split == split and t.status in ok]

    def counts(self) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for t in self.tasks:
            bucket = result.setdefault(t.split, {VALID: 0, INVALID: 0, UNVERIFIED: 0})
            bucket[t.status] = bucket.get(t.status, 0) + 1
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"created_at": self.created_at, "counts": self.counts(),
                "load_errors": self.load_errors, "tasks": [t.to_dict() for t in self.tasks]}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ValidationReport:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([TaskValidation.from_dict(t) for t in data["tasks"]], data.get("load_errors", []),
                    data.get("created_at", 0.0))


# ------------------------------------------------------------ static checks
_LEAK = re.compile(r"^\s*(COPY|ADD)\b.*\b(tests?|solution|solve\.sh|test\.sh)\b", re.IGNORECASE | re.MULTILINE)


def static_checks(task: Task) -> list[Check]:
    checks: list[Check] = []
    for problem in task.unsupported:
        checks.append(Check("supported", FAIL, problem))
    if not task.test_script.is_file():
        checks.append(Check("structure", FAIL, "tests/test.sh is missing"))
    else:
        # test.sh often hands over to a helper (run_tests.py, a Makefile...): look at every test file.
        texts = []
        for path in sorted(task.tests_dir.rglob("*")):
            if path.is_file() and path.stat().st_size < 2_000_000:
                texts.append(path.read_text(encoding="utf-8", errors="replace"))
        if not any("reward" in text or "/logs/verifier" in text for text in texts):
            checks.append(Check("structure", WARN, "no file in tests/ mentions /logs/verifier/reward.*"))
    if not task.has_solution:
        checks.append(Check("oracle", WARN, "solution/solve.sh is missing: the grader cannot be verified"))
    checks += milestone_checks(task)
    if task.dockerfile_dir is not None:
        dockerfile = (task.dockerfile_dir / "Dockerfile").read_text(encoding="utf-8", errors="replace")
        if _LEAK.search(dockerfile):
            checks.append(Check("leakage", FAIL, "Dockerfile copies tests/ or solution/ into the image the agent sees"))
        for leaked in ("test.sh", "solve.sh"):
            if any(task.dockerfile_dir.rglob(leaked)):
                checks.append(Check("leakage", FAIL, f"environment/ contains {leaked}; the agent could read it"))
    if task.network == "allowlist":
        hosts = ", ".join(task.allowed_hosts) or "none"
        checks.append(Check("network", WARN if task.allowed_hosts else PASS,
                            f"allowlist (hosts: {hosts}) runs with no network in forge's Docker sandbox"
                            + ("; tasks that need those hosts will fail" if task.allowed_hosts else "")))
    if task.verifier_mode == "shared" and task.verifier_network == "public" and task.network != "public":
        checks.append(Check("network", WARN, "the verifier asks for network but shares the agent's offline "
                                             "container; it runs without network"))
    if not checks or all(c.status != FAIL for c in checks):
        checks.insert(0, Check("structure", PASS, "Harbor task layout"))
    return checks


def milestone_checks(task: Task) -> list[Check]:
    """The CrossStack-style [metadata] fields, when a task uses them."""
    meta, checks = task.metadata, []
    if "forge_milestones" in meta:
        raw = meta["forge_milestones"]
        if not task.milestones:
            checks.append(Check("milestones", FAIL, "forge_milestones must be a non-empty list of names"))
        elif len(set(raw)) != len(raw):
            checks.append(Check("milestones", FAIL, "forge_milestones has duplicates"))
    from .mutants import checks as mutant_checks
    for mutant, problem in mutant_checks(task):
        checks.append(Check("mutants", FAIL, f"solution/mutants/{mutant}.sh: {problem}"))
    if task.mutants and not task.has_solution:
        checks.append(Check("mutants", WARN, "mutants without solution/solve.sh: they run, but nothing shows "
                            "the tests can pass at all"))
    if "forge_seed_command" in meta and task.seed_command is None:
        checks.append(Check("seeds", FAIL, "forge_seed_command must be a non-empty shell command"))
    if "forge_start_steps" in meta and task.start_steps is None:
        checks.append(Check("seeds", FAIL, "forge_start_steps must be an absolute path in the image"))
    if "forge_start_milestone" in meta and task.start_milestone is None:
        checks.append(Check("milestones", FAIL, f"forge_start_milestone {meta['forge_start_milestone']!r} is not "
                                                "one of forge_milestones"))
    if "forge_broken_milestones" in meta:
        raw = meta["forge_broken_milestones"]
        if not (isinstance(raw, list) and raw and set(raw) <= set(task.milestones)):
            checks.append(Check("milestones", FAIL, "forge_broken_milestones must be a non-empty list of "
                                                    "forge_milestones"))
    if "forge_tier" in meta and task.tier not in (1, 2, 3):
        checks.append(Check("metadata", WARN, "forge_tier should be 1, 2 or 3"))
    if "forge_domains" in meta and not task.domains:
        checks.append(Check("metadata", WARN, "forge_domains should be a non-empty list of names"))
    if "forge_readonly" in meta:
        raw = meta["forge_readonly"]
        if not (isinstance(raw, list) and raw and all(isinstance(p, str) and p.strip() for p in raw)):
            checks.append(Check("readonly", FAIL, "forge_readonly must be a non-empty list of path patterns"))
    return checks


def _nop_milestone_check(task: Task, values: dict[str, float]) -> Check:
    """Doing nothing must pass no milestone, except those a training variant starts with. A bug-fix task's
    untouched image must pass the milestones before the bug and fail the ones the bug breaks."""
    done = set(task.done_milestones)
    missing = [m for m in task.done_milestones if values.get(m, 0.0) < 1.0 - 1e-9]
    if task.broken_milestones:
        mutant = task.metadata.get("forge_mutant", "?")
        if missing:
            return Check("nop", FAIL, f"the mutant {mutant} also breaks {', '.join(missing)}: add it to the "
                                      "mutant's must-fail header, or fix the mutant")
        intact = [m for m in task.broken_milestones if values.get(m, 0.0) >= 1.0 - 1e-9]
        if intact:
            return Check("nop", FAIL, f"the untouched image passes {', '.join(intact)}: the mutant {mutant} did "
                                      "not break it here (does it need a running service or the seed?)")
        return Check("nop", PASS, f"the bug breaks {', '.join(task.broken_milestones)}"
                                  + (f"; {', '.join(task.done_milestones)} still pass" if done else ""))
    leaked = [m for m in task.milestones if m not in done and values.get(m, 0.0) > 0]
    if missing:
        return Check("nop", FAIL, f"this variant starts at {task.start_milestone}, but the untouched image does "
                                  f"not pass {', '.join(missing)}: a solution step did not finish its milestone")
    if leaked and len(leaked) == len(task.milestones) - len(done):
        return Check("nop", FAIL, "tests pass every milestone without the agent doing anything")
    if leaked:
        return Check("nop", WARN, f"doing nothing already passes milestone(s) {', '.join(leaked)}")
    if done:
        return Check("nop", PASS, f"doing nothing passes only the milestones this variant starts with "
                                  f"({', '.join(task.done_milestones)})")
    return Check("nop", PASS, "doing nothing scores 0 on every milestone")


def environment_checks(task: Task, cfg: ForgeConfig, gpus_available: int | None) -> list[Check]:
    """Checks that depend on this machine and this agent, not only on the task folder."""
    checks: list[Check] = []
    root_agent = not (task.agent_user or cfg.sandbox.default_user) and cfg.sandbox.security != "strict"
    if root_agent and task.verifier_mode == "shared":
        checks.append(Check("isolation", WARN, "the agent runs as root and the tests run in its container, so it "
                                               "could alter the grader's tools; forge checks for this "
                                               "(reward.integrity_check), but prefer [agent] user = \"1000\", "
                                               "sandbox.security: strict or a separate verifier"))
    if task.mcp_servers:
        from ..agent.tools import MCP_TOOLS
        try:
            from ..agents import load_agent
            names = set(load_agent(cfg).tool_names)
        except Exception:
            names = set()
        if not names & set(MCP_TOOLS):
            servers = ", ".join(s["name"] for s in task.mcp_servers)
            checks.append(Check("mcp", WARN, f"the task offers MCP server(s) {servers}, but the agent has no MCP "
                                             f"tools: add {' and '.join(MCP_TOOLS)} to agent.tools"))
    if task.gpus and gpus_available is not None and gpus_available < task.gpus:
        checks.append(Check("gpu", SKIP, f"needs {task.gpus} GPU(s); {gpus_available} available for task "
                                         "containers (sandbox.task_gpus)"))
    return checks


# ------------------------------------------------------------ similarity
def _shingles(text: str, size: int = 5) -> set[str]:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    if len(norm) <= size:
        return {norm}
    return {norm[i:i + size] for i in range(len(norm) - size + 1)}


def similarity(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def cross_split_checks(train: list[Task], test: list[Task], threshold: float) -> dict[tuple[str, str], list[Check]]:
    """Duplicate ids and train/test contamination. Keyed by (split, task_id)."""
    found: dict[tuple[str, str], list[Check]] = {}
    for split, tasks in (("train", train), ("test", test)):
        seen: dict[str, int] = {}
        for task in tasks:
            seen[task.id] = seen.get(task.id, 0) + 1
        for task in tasks:
            if seen[task.id] > 1:
                found.setdefault((split, task.id), []).append(
                    Check("unique-id", FAIL, f"task id '{task.id}' appears {seen[task.id]} times in {split}"))
    train_shingles = [(t, _shingles(t.instruction)) for t in train]
    for test_task in test:
        test_sh = _shingles(test_task.instruction)
        for train_task, train_sh in train_shingles:
            reason = None
            if train_task.id == test_task.id:
                reason = f"same id as train task '{train_task.id}'"
            elif train_task.content_hash == test_task.content_hash:
                reason = f"identical files to train task '{train_task.id}'"
            else:
                score = len(test_sh & train_sh) / max(1, len(test_sh | train_sh))
                if score >= threshold:
                    reason = f"instruction {score:.0%} similar to train task '{train_task.id}'"
            if reason:
                found.setdefault(("test", test_task.id), []).append(Check("contamination", FAIL, reason))
                found.setdefault(("train", train_task.id), []).append(
                    Check("contamination", WARN, f"overlaps test task '{test_task.id}'"))
    return found


# ------------------------------------------------------------ docker checks
def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.monotonic()
    value = fn()
    return value, time.monotonic() - start


def dynamic_checks(task: Task, cfg: ForgeConfig, images: ImageCache,
                   factory: SandboxFactory | None = None) -> tuple[list[Check], list[float], float | None, float | None]:
    checks: list[Check] = []
    oracle_rewards: list[float] = []
    nop_reward: float | None = None
    oracle_time: float | None = None

    try:
        _, took = _timed(lambda: images.ensure(task))
        checks.append(Check("build", PASS, task.image_tag, took))
    except SandboxError as exc:
        checks.append(Check("build", FAIL, str(exc)[-1500:]))
        return checks, oracle_rewards, nop_reward, oracle_time

    if task.has_solution:
        details = []
        clean_lost: list[str] = []
        readonly_hits: list[str] = []
        seeds: list[int] = []
        for run in range(max(1, cfg.validation.oracle_runs)):
            runtime = TaskRuntime(task, cfg, images, factory)
            tag = f"run {run + 1}" + (f" (seed {runtime.seed})" if runtime.seed is not None else "")
            if runtime.seed is not None:
                seeds.append(runtime.seed)
            try:
                started = time.monotonic()
                runtime.start()
                solve = runtime.run_oracle()
                result = runtime.verify()
                took = time.monotonic() - started
                oracle_time = max(oracle_time or 0.0, took)
                oracle_rewards.append(result.reward)
                absent = [m for m in task.milestones if m not in result.rewards]
                if task.milestones and not result.error and "reward" not in result.rewards and absent:
                    details.append(f"{tag}: reward.json has no score for milestone(s) {', '.join(absent)}")
                for flag in result.integrity:
                    if flag.get("rule") == "readonly_modified":
                        readonly_hits.append(f"{tag}: {flag.get('command', '')}")
                room = result.clean_room or {}
                if room.get("lost"):
                    clean_lost = room["lost"]
                elif room.get("error"):
                    details.append(f"{tag}: clean room: {room['error']}")
                if result.error:
                    details.append(f"{tag}: {result.error}")
                elif solve.exit_code != 0:
                    details.append(f"{tag}: solve.sh exited {solve.exit_code}")
            except SandboxError as exc:
                oracle_rewards.append(0.0)
                details.append(f"{tag}: {exc}")
            finally:
                runtime.close()
        passed = [r >= 1.0 - 1e-9 for r in oracle_rewards]
        if all(passed):
            note = "; ".join(details)
            checks.append(Check("oracle", PASS, f"reward 1.0 on {len(passed)}/{len(passed)} runs"
                                + (f" (warnings: {note})" if note else ""), oracle_time or 0.0))
        elif any(passed):
            checks.append(Check("oracle", FAIL, f"flaky: rewards {oracle_rewards}. " + "; ".join(details)))
        else:
            checks.append(Check("oracle", FAIL, f"oracle does not pass: rewards {oracle_rewards}. "
                                + "; ".join(details)[-1500:]))
        if seeds and all(r >= 1.0 - 1e-9 for r in oracle_rewards):
            checks.append(Check("seeds", PASS, f"the reference solution passes on {len(seeds)} episode seeds "
                                f"({', '.join(map(str, seeds))}); each episode gets its own"))
        if readonly_hits:
            checks.append(Check("readonly", FAIL, "the reference solution changes files the task declares "
                                "read-only ([metadata] forge_readonly): " + "; ".join(readonly_hits)[-800:]))
        if clean_lost:
            what = ", ".join(clean_lost)
            checks.append(Check("clean-room", FAIL, f"the reference solution passes ({what}) only in its own container, "
                                "not on its deliverables alone in a fresh one: list everything the tests need in "
                                "[metadata] forge_deliverables (now: " + ", ".join(deliverables(task)) + "), or set "
                                "forge_clean_room = false if the task must be graded where the agent worked"))
        elif cfg.reward.clean_room != "off" and task.has_solution and oracle_rewards and all(
                r >= 1.0 - 1e-9 for r in oracle_rewards) and task.verifier_mode == "shared" and deliverables(task) \
                and task.metadata.get("forge_clean_room", True) is not False:
            checks.append(Check("clean-room", PASS, "the reference solution passes on its deliverables alone ("
                                + ", ".join(deliverables(task)) + ")"))
        if oracle_time and task.agent_timeout_sec and oracle_time > 0.8 * task.agent_timeout_sec:
            checks.append(Check("timing", WARN, f"oracle needs {oracle_time:.0f}s of a "
                                f"{task.agent_timeout_sec:.0f}s agent budget"))

    if cfg.validation.check_nop:
        runtime = TaskRuntime(task, cfg, images, factory)
        try:
            runtime.start()
            result = runtime.verify()
            nop_reward = result.reward
            if result.error and "no reward file" not in result.error:
                checks.append(Check("nop", WARN, f"verifier errored on an untouched environment: {result.error}"))
            if task.milestones and "reward" not in result.rewards and not result.error:
                checks.append(_nop_milestone_check(task, result.rewards))
            elif nop_reward >= 1.0 - 1e-9:
                checks.append(Check("nop", FAIL, "tests pass without the agent doing anything"))
            elif nop_reward > 0:
                checks.append(Check("nop", WARN, f"doing nothing already earns reward {nop_reward:.2f}"))
            else:
                checks.append(Check("nop", PASS, "doing nothing scores 0"))
        except SandboxError as exc:
            checks.append(Check("nop", FAIL, f"sandbox error: {exc}"))
        finally:
            runtime.close()
    return checks, oracle_rewards, nop_reward, oracle_time


def _status(checks: list[Check], has_solution: bool) -> str:
    if any(c.status == FAIL for c in checks):
        return INVALID
    if any(c.status == SKIP for c in checks):
        return UNVERIFIED                 # e.g. needs GPUs this machine does not have
    return VALID if has_solution else UNVERIFIED


# ------------------------------------------------------------ cache
def _cache_key(task: Task, cfg: ForgeConfig) -> str:
    v = cfg.validation
    return (f"{CHECK_VERSION}:{task.content_hash}:{v.oracle_runs}:{int(v.check_nop)}:{cfg.sandbox.network}:"
            f"{cfg.reward.milestones}:{cfg.reward.clean_room}")


def _load_cache(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------------ entry point
def validate_tasks(cfg: ForgeConfig, splits: tuple[str, ...] = ("train", "test"),
                   images: ImageCache | None = None, sandbox_factory: SandboxFactory | None = None,
                   docker: bool = True, progress: Callable[[TaskValidation], None] | None = None,
                   only: set[str] | None = None) -> ValidationReport:
    images = images or ImageCache(cfg.sandbox.docker_bin)
    loaded: dict[str, list[Task]] = {"train": [], "test": []}
    load_errors: list[LoadError] = []
    for split in splits:
        directory = cfg.train_dir if split == "train" else cfg.test_dir
        tasks, errors = load_split(directory, split)
        loaded[split] = [t for t in tasks if not only or t.id in only]
        load_errors.extend(errors)

    cross = cross_split_checks(loaded["train"], loaded["test"], cfg.validation.similarity_threshold)
    cache_path = cfg.cache_dir / "validation_cache.json"
    cache = _load_cache(cache_path) if cfg.validation.use_cache else {}
    cache_lock = threading.Lock()
    gpus_available: int | None = None
    if any(t.gpus for split in splits for t in loaded[split]):
        from ..env.runtime import task_gpu_pool
        pool = task_gpu_pool(cfg)
        gpus_available = len(pool.devices) if pool is not None else None

    def run(task: Task) -> TaskValidation:
        record = TaskValidation(task.id, task.split, str(task.path), task.category, task.difficulty,
                                content_hash=task.content_hash)
        checks = static_checks(task) + environment_checks(task, cfg, gpus_available)
        static_failed = any(c.status == FAIL for c in checks)
        no_gpus = any(c.name == "gpu" and c.status == SKIP for c in checks)
        key = _cache_key(task, cfg)
        if docker and not static_failed and not no_gpus:
            hit = cache.get(key)
            if hit:
                checks += [Check(**c) for c in hit["checks"]]
                record.oracle_rewards = hit.get("oracle_rewards", [])
                record.nop_reward = hit.get("nop_reward")
                record.oracle_duration_sec = hit.get("oracle_duration_sec")
                record.cached = True
            else:
                dyn, rewards, nop, took = dynamic_checks(task, cfg, images, sandbox_factory)
                checks += dyn
                record.oracle_rewards, record.nop_reward, record.oracle_duration_sec = rewards, nop, took
                # Only successes are cached: failures are often environmental (registry, base image,
                # Docker hiccups) and are exactly what the user is about to fix and re-check.
                if not any(c.status == FAIL for c in dyn):
                    with cache_lock:
                        cache[key] = {"checks": [asdict(c) for c in dyn], "oracle_rewards": rewards,
                                      "nop_reward": nop, "oracle_duration_sec": took}
        elif not docker:
            checks.append(Check("docker", SKIP, "docker checks skipped (--no-docker)"))
        checks += cross.get((task.split, task.id), [])
        record.checks = checks
        status = _status(checks, task.has_solution)
        if not docker and status == VALID:
            status = UNVERIFIED  # the layout is fine but nothing was executed
        record.status = status
        if progress:
            progress(record)
        return record

    all_tasks = loaded["train"] + loaded["test"]
    workers = max(1, min(cfg.sandbox.max_concurrency, len(all_tasks) or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, all_tasks))

    if cfg.validation.use_cache and docker:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    unreadable = [{"path": str(e.path), "message": e.message} for e in load_errors]
    return ValidationReport(results, unreadable)
