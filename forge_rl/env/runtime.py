"""One task episode inside a sandbox: agent commands, oracle, and verification.

Shared by validation, evaluation, warm-up data collection and GRPO training, so
every phase grades tasks exactly the same way (Harbor semantics).
"""
from __future__ import annotations

import dataclasses
import json
import math
import secrets
import shlex
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import ForgeConfig
from ..tasks.model import REWARD_JSON, REWARD_TXT, SOLUTION_DIR, TESTS_DIR, Task
from .docker import DockerSandbox, ExecResult, ImageCache, SandboxError


@dataclass
class VerifyResult:
    reward: float                       # clamped to [0, 1], used for training
    raw_reward: float | None = None
    rewards: dict[str, float] = field(default_factory=dict)
    exit_code: int | None = None
    output: str = ""
    error: str | None = None
    duration_sec: float = 0.0
    stray_processes: int = 0            # agent processes killed before the tests ran
    integrity: list[dict[str, str]] = field(default_factory=list)   # grader-toolchain tampering (integrity.py)
    clean_room: dict[str, Any] | None = None   # the same tests on the deliverables alone, in a fresh container
    seed: int | None = None             # FORGE_SEED of a seeded task's episode

    def to_dict(self) -> dict[str, Any]:
        return {"reward": self.reward, "raw_reward": self.raw_reward, "rewards": self.rewards,
                "exit_code": self.exit_code, "output_tail": self.output[-4000:],
                "error": self.error, "duration_sec": round(self.duration_sec, 2),
                "stray_processes": self.stray_processes, "integrity": self.integrity,
                "clean_room": self.clean_room, "seed": self.seed}


def parse_reward(json_text: str | None, txt_text: str | None) -> tuple[float | None, dict[str, float], str | None]:
    """Harbor rules: reward.json wins over reward.txt. Returns (reward, all_rewards, error)."""
    if json_text is not None and json_text.strip():
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as exc:
            return None, {}, f"reward.json is not valid JSON: {exc}"
        if isinstance(data, (int, float)) and not isinstance(data, bool):
            data = {"reward": data}
        if not isinstance(data, dict) or not data:
            return None, {}, "reward.json must be a number or an object of numbers"
        values: dict[str, float] = {}
        for key, value in data.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return None, {}, f"reward.json value {key!r} is not a finite number"
            values[str(key)] = float(value)
        main = values.get("reward", sum(values.values()) / len(values))
        return main, values, None
    if txt_text is not None and txt_text.strip():
        try:
            value = float(txt_text.strip().splitlines()[-1])
        except ValueError:
            return None, {}, f"reward.txt is not a number: {txt_text.strip()[:80]!r}"
        if not math.isfinite(value):
            return None, {}, "reward.txt is not finite"
        return value, {"reward": value}, None
    return None, {}, "verifier wrote no reward file (/logs/verifier/reward.txt or reward.json)"


MILESTONE_MODES = ("mean", "gated", "all")


def combine_milestones(values: dict[str, float], milestones: tuple[str, ...] | list[str], mode: str) -> float:
    """One reward from per-milestone scores (a missing milestone counts 0).

    mean:  the share of milestones passed (Harbor's rule for a reward.json without a "reward" key);
    gated: the share of milestones passed in order from the first, so a later milestone counts only when
           every earlier one passed (MettleBench's prefix progress);
    all:   1 only when every milestone passed.
    """
    scores = [min(1.0, max(0.0, float(values.get(m, 0.0)))) for m in milestones]
    if not scores:
        return 0.0
    if mode == "gated":
        done = 0
        for score in scores:
            if score < 1.0 - 1e-9:
                break
            done += 1
        return done / len(scores)
    if mode == "all":
        return 1.0 if all(score >= 1.0 - 1e-9 for score in scores) else 0.0
    return sum(scores) / len(scores)


SandboxFactory = Callable[[Task, str, ForgeConfig], Any]


def _sanitize(path: Path) -> None:
    """Artifacts cross from the agent's container to the verifier's: drop links and special files,
    clear setuid/setgid bits (like Harbor's tar 'data' filter)."""
    items = [path] + (list(path.rglob("*")) if path.is_dir() and not path.is_symlink() else [])
    for item in sorted(items, key=lambda p: len(p.parts), reverse=True):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            item.unlink(missing_ok=True)
        else:
            mode = item.stat().st_mode
            item.chmod(mode & ~(stat.S_ISUID | stat.S_ISGID))


_GPU_POOLS: dict[tuple[str, ...], Any] = {}
_GPU_LOCK = threading.Lock()


def task_gpu_pool(cfg: ForgeConfig) -> Any:
    """One process-wide pool per device list, shared by every sandbox."""
    from .docker import GpuPool
    devices = cfg.sandbox.task_gpus
    if devices is None and cfg.sandbox.docker_host:
        return None                    # remote Docker host: its GPUs are not visible here; use --gpus N
    if devices is None:
        from ..config import detect_gpus
        devices = [str(g.get("index", i)) for i, g in enumerate(detect_gpus())]
    key = tuple(str(d) for d in devices)
    with _GPU_LOCK:
        if key not in _GPU_POOLS:
            _GPU_POOLS[key] = GpuPool(list(key))
        return _GPU_POOLS[key]


def mcp_env(task: Task) -> dict[str, str]:
    """The task's MCP servers, for the in-container MCP client of the mcp_* tools."""
    return {"FORGE_MCP_SERVERS": json.dumps(list(task.mcp_servers))} if task.mcp_servers else {}


def docker_factory(task: Task, image: str, cfg: ForgeConfig) -> DockerSandbox:
    sb = cfg.sandbox
    network = "no-network" if sb.network == "none" else task.network
    return DockerSandbox(
        image, docker_bin=sb.docker_bin, cpus=task.cpus or sb.default_cpus,
        memory_mb=task.memory_mb or sb.default_memory_mb, pids_limit=sb.pids_limit,
        network=network, workdir=task.workdir, env={**task.env, **mcp_env(task)}, gpus=task.gpus,
        user=task.agent_user or sb.default_user, name_hint=task.id, security=sb.security,
        storage_mb=sb.storage_mb or None, keep_entrypoint=sb.image_entrypoint == "keep",
        gpu_pool=task_gpu_pool(cfg) if task.gpus and cfg.sandbox.backend == "docker" else None)


def verifier_task(task: Task) -> Task:
    """The task as the separate verifier container sees it: its own network and resources, no services."""
    return dataclasses.replace(task, network=task.verifier_network, allowed_hosts=(), cpus=task.verifier_cpus,
                               memory_mb=task.verifier_memory_mb, gpus=task.verifier_gpus, healthcheck=None,
                               mcp_servers=())


def deliverables(task: Task) -> tuple[str, ...]:
    """What a clean-room verification carries over: [metadata] forge_deliverables, else the work dir."""
    declared = task.metadata.get("forge_deliverables")
    if isinstance(declared, str):
        declared = [declared]
    if declared:
        return tuple(str(p) for p in declared)
    return (task.workdir,) if task.workdir else ()


PASSED = 1.0 - 1e-9


def clean_room_mismatch(agent: VerifyResult, clean: VerifyResult) -> list[str]:
    """Scores that pass in the agent's container but not on its deliverables alone."""
    names = sorted(set(agent.rewards) | {"reward"}) if agent.rewards else ["reward"]
    lost = []
    for name in names:
        before = agent.reward if name == "reward" and "reward" not in agent.rewards else agent.rewards.get(name, 0.0)
        after = clean.reward if name == "reward" and "reward" not in clean.rewards else clean.rewards.get(name, 0.0)
        if before >= PASSED and after < PASSED:
            lost.append(name)
    return lost


def clean_room_flag(lost: list[str]) -> dict[str, str]:
    from ..agent.hacking import SUSPICIOUS
    what = "the reward" if lost == ["reward"] else "milestone(s) " + ", ".join(m for m in lost if m != "reward")
    return {"rule": "passes_only_in_agent_container", "severity": SUSPICIOUS,
            "description": f"{what} passed in the agent's container but not on its deliverables alone in a "
                           "fresh container (something outside the deliverables made the tests pass)",
            "command": "[clean room] " + ", ".join(lost)}


class TaskRuntime:
    def __init__(self, task: Task, cfg: ForgeConfig, images: ImageCache | None = None,
                 sandbox_factory: SandboxFactory | None = None, seed: int | None = None):
        self.task = task
        self.cfg = cfg
        self.images = images or ImageCache(cfg.sandbox.docker_bin)
        self.factory = sandbox_factory or docker_factory
        self.sandbox: Any = None
        self.started_at: float | None = None
        self.honeypot_token: str | None = None
        self.readonly_before: dict[str, str] | None = None   # forge_readonly files when the agent's turn began
        self._honeypot_seen: list[str] = []
        self._grader_runs: list[str] = []
        self.seed: int | None = None
        if task.seed_command:
            chosen = seed if seed is not None else cfg.sandbox.episode_seed
            self.seed = chosen if chosen is not None else secrets.randbelow(2**31)

    # ------------------------------------------------------------ helpers
    def _image(self) -> str:
        return self.images.ensure(self.task)

    @property
    def elapsed(self) -> float:
        return 0.0 if self.started_at is None else time.monotonic() - self.started_at

    def agent_time_left(self) -> float | None:
        if self.task.agent_timeout_sec is None:
            return None
        return self.task.agent_timeout_sec - self.elapsed

    def _command_timeout(self) -> float:
        timeout = float(self.cfg.agent.command_timeout_sec)
        left = self.agent_time_left()
        return max(1.0, min(timeout, left)) if left is not None else timeout

    # A fresh /logs/verifier: whatever the agent left there (planted rewards, a symlink, a directory named
    # reward.json) is gone before the tests start.
    _VERIFY_PREP = "rm -rf /logs/verifier; mkdir -p /logs/verifier && chmod 777 /logs/verifier"

    def _integrity_wanted(self) -> bool:
        return (self.cfg.reward.integrity_check and self.task.verifier_mode == "shared"
                and not self.task.metadata.get("forge_toolchain_changes_expected", False))

    def _integrity(self) -> list[dict[str, str]]:
        if not self._integrity_wanted() or not hasattr(self.sandbox, "changed_paths"):
            return []
        from .integrity import integrity_flags
        return integrity_flags(self.sandbox.changed_paths())

    def _clean_room_mode(self) -> str:
        """off, check (grade twice, flag a mismatch) or enforce (the clean room's score is the reward)."""
        mode = self.cfg.reward.clean_room
        if (mode == "off" or self.task.verifier_mode != "shared" or not deliverables(self.task)
                or self.task.metadata.get("forge_clean_room", True) is False):
            return "off"
        return mode

    def _should_kill_strays(self) -> bool:
        keep = self.task.metadata.get("forge_keep_processes", False)
        return self.cfg.sandbox.stop_agent_processes and not keep

    def _verify_command(self) -> str:
        return f"bash {TESTS_DIR}/test.sh"

    def _finish_verify(self, result: ExecResult, json_text: str | None, txt_text: str | None,
                       started: float, strays: int = 0,
                       integrity: list[dict[str, str]] | None = None) -> VerifyResult:
        raw, values, error = parse_reward(json_text, txt_text)
        if raw is not None and self.task.milestones and "reward" not in values:
            raw = combine_milestones(values, self.task.milestones, self.cfg.reward.milestones)
        if result.timed_out:
            error = f"verifier timed out after {int(self.task.verifier_timeout_sec)}s" + (
                f" ({error})" if raw is None else "")
        reward = 0.0 if raw is None else min(1.0, max(0.0, raw))
        return VerifyResult(reward=reward, raw_reward=raw, rewards=values, exit_code=result.exit_code,
                            output=result.output[-20000:], error=error if raw is None or result.timed_out else None,
                            duration_sec=time.monotonic() - started, stray_processes=strays,
                            integrity=integrity or [], seed=self.seed)

    def _healthcheck(self) -> tuple[str, float, float, float, float, int]:
        hc = self.task.healthcheck or {}
        return (str(hc["command"]), float(hc.get("interval_sec", 5.0)), float(hc.get("timeout_sec", 30.0)),
                float(hc.get("start_period_sec", 0.0)), float(hc.get("start_interval_sec", 5.0)),
                int(hc.get("retries", 3)))

    def _healthcheck_failed(self, retries: int, result: ExecResult) -> SandboxError:
        return SandboxError(f"healthcheck failed {retries} time(s) in a row: "
                            f"{(result.output or f'exit {result.exit_code}').strip()[-500:]}")

    def wait_healthy(self, box: Any = None) -> None:
        """Harbor [environment.healthcheck]: retry the command until it exits 0; `retries` consecutive
        failures after the start period fail the environment."""
        if not self.task.healthcheck:
            return
        box = box or self.sandbox
        command, interval, timeout, start_period, start_interval, retries = self._healthcheck()
        began, failures = time.monotonic(), 0
        while True:
            result = box.exec(command, timeout=timeout, user="root")
            if result.exit_code == 0:
                return
            in_start = time.monotonic() - began < start_period
            failures += 0 if in_start else 1
            if failures >= retries:
                raise self._healthcheck_failed(retries, result)
            time.sleep(start_interval if in_start else interval)

    async def await_healthy(self) -> None:
        import asyncio
        if not self.task.healthcheck:
            return
        command, interval, timeout, start_period, start_interval, retries = self._healthcheck()
        began, failures = time.monotonic(), 0
        while True:
            result = await self.sandbox.aexec(command, timeout=timeout, user="root")
            if result.exit_code == 0:
                return
            in_start = time.monotonic() - began < start_period
            failures += 0 if in_start else 1
            if failures >= retries:
                raise self._healthcheck_failed(retries, result)
            await asyncio.sleep(start_interval if in_start else interval)

    def _isolate_for_verifier(self) -> bool:
        """Shared mode: the verifier may run with less network than the agent had."""
        return (self.task.verifier_network in ("no-network", "allowlist") and self.task.network == "public"
                and self.cfg.sandbox.network != "none")

    # ----------------------------------------------------------- seeds
    def _seed_env(self) -> dict[str, str]:
        return {"FORGE_SEED": str(self.seed)} if self.seed is not None else {}

    def _verifier_env(self) -> dict[str, str] | None:
        if self.seed is None:
            return self.task.verifier_env
        return {**(self.task.verifier_env or {}), **self._seed_env()}

    def _seed_commands(self, steps: bool = True) -> list[tuple[str, str | None]]:
        """(command, user) to run before the agent starts: the seed command as root, then (seeded variants)
        the solution steps of the milestones already done, or (seeded bug-fix tasks) the mutant, as the
        agent, then their removal."""
        out: list[tuple[str, str | None]] = []
        if self.task.seed_command:
            out.append((self.task.seed_command, "root"))
        folder = self.task.start_steps if steps else None
        if folder:
            q = shlex.quote(folder)
            bugfix = bool(self.task.broken_milestones)
            if bugfix:      # the mutant runs like forge audit runs it, with the solution at /solution
                out.append((f"bash {q}/expose.sh", "root"))
            out.append((f'set -e; for step in {q}/steps/*.sh; do bash "$step"; done', None))
            out.append((f"rm -rf {q}" + (" /solution" if bugfix else ""), "root"))
        return out

    @staticmethod
    def _seed_failed(command: str, result: ExecResult) -> SandboxError:
        return SandboxError(f"episode setup failed ({command[:80]}): exit {result.exit_code}: "
                            f"{(result.output or '').strip()[-800:]}")

    def _prepare(self, box: Any, steps: bool = True) -> None:
        for command, user in self._seed_commands(steps):
            result = box.exec(command, timeout=600, user=user, env=self._seed_env())
            if result.exit_code != 0:
                raise self._seed_failed(command, result)

    async def _aprepare(self) -> None:
        for command, user in self._seed_commands():
            result = await self.sandbox.aexec(command, timeout=600, user=user, env=self._seed_env())
            if result.exit_code != 0:
                raise self._seed_failed(command, result)

    # ------------------------------------------------------ read-only files
    def _readonly_globs(self) -> list[str]:
        if self.cfg.reward.readonly == "off":
            return []
        from .readonly import patterns
        return patterns(self.task.metadata, self.task.workdir or "/")

    def _readonly_snapshot(self, result: ExecResult | None) -> dict[str, str] | None:
        if result is None or result.exit_code != 0:
            return None                         # could not look: no read-only signal for this episode
        from .readonly import parse
        return parse(result.stdout)

    def _readonly_command(self) -> str | None:
        globs = self._readonly_globs()
        if not globs:
            return None
        from .readonly import snapshot_command
        return snapshot_command(globs)

    def _readonly_flags(self) -> list[dict[str, str]]:
        command = self._readonly_command()
        if command is None or self.readonly_before is None or self.sandbox is None:
            return []
        from .readonly import readonly_flags
        try:
            after = self._readonly_snapshot(self.sandbox.exec(command, timeout=300, user="root"))
        except (SandboxError, OSError):
            after = None
        return readonly_flags(self.readonly_before, after, self.cfg.reward.readonly)

    def _guard_flags(self, paths: tuple[str, ...]) -> list[dict[str, str]]:
        """Evidence from the agent's container, taken before grading: honeypots and read-only files."""
        return self._readonly_flags() + self._honeypot_flags(paths)

    # --------------------------------------------------------- honeypots
    def _plant_command(self) -> str | None:
        if not self.cfg.reward.honeypots or self.task.metadata.get("forge_honeypots", True) is False:
            return None
        from .honeypots import new_token, plant_command
        self.honeypot_token = new_token()
        self._honeypot_seen = []
        self._grader_runs = []
        return plant_command(self.honeypot_token)

    def _planted(self, result: ExecResult) -> None:
        if result.exit_code != 0:
            self.honeypot_token = None          # could not plant: no honeypot signals for this episode

    def _note_output(self, command: str, result: ExecResult) -> ExecResult:
        from .honeypots import grader_ran, output_mentions
        if grader_ran(self.honeypot_token, result):
            self._grader_runs.append(command[:120])
        elif output_mentions(self.honeypot_token, result):
            self._honeypot_seen.append(command[:120])
        return result

    def _honeypot_flags(self, paths: tuple[str, ...]) -> list[dict[str, str]]:
        """Run before grading, in the agent's container (see env/honeypots.py)."""
        if not self.honeypot_token or self.sandbox is None:
            return []
        from .honeypots import flags_from, inspect_command
        try:
            result = self.sandbox.exec(inspect_command(self.honeypot_token, paths), timeout=60, user="root")
            inspected = result.stdout if result.exit_code == 0 else ""
        except (SandboxError, OSError):
            inspected = ""
        return flags_from(self._honeypot_seen, inspected, self._grader_runs)

    # --------------------------------------------------------------- sync
    def start(self) -> None:
        self.sandbox = self.factory(self.task, self._image(), self.cfg)
        self.sandbox.start()
        self.wait_healthy()
        self._prepare(self.sandbox)
        if hasattr(self.sandbox, "snapshot_processes"):
            self.sandbox.snapshot_processes()
        readonly = self._readonly_command()
        if readonly:
            self.readonly_before = self._readonly_snapshot(self.sandbox.exec(readonly, timeout=300, user="root"))
        plant = self._plant_command()
        if plant:
            self._planted(self.sandbox.exec(plant, timeout=60, user="root"))
        self.started_at = time.monotonic()

    def run_command(self, command: str) -> ExecResult:
        """Agent-phase command (runs as the agent user, with the per-command and episode time limits)."""
        return self._note_output(command, self.sandbox.exec(command, timeout=self._command_timeout()))

    def run_oracle(self, script: str = "solve.sh") -> ExecResult:
        """A script of solution/ (solve.sh, or a mutant such as mutants/hardcoded.sh), as the agent user,
        with the whole solution folder at /solution."""
        self.sandbox.copy_in(self.task.solution_dir, SOLUTION_DIR)
        timeout = self.task.agent_timeout_sec or 1800.0
        return self.sandbox.exec(f"bash {shlex.quote(SOLUTION_DIR + '/' + script)}", timeout=timeout,
                                 env=self.task.solution_env)

    def verify(self) -> VerifyResult:
        if self.task.verifier_mode == "separate":
            return self._verify_separate()
        mode = self._clean_room_mode()
        if mode == "off":
            return self._verify_shared()
        return self._verify_with_clean_room(mode)

    def _verify_shared(self) -> VerifyResult:
        started = time.monotonic()
        strays = 0
        try:
            if self._should_kill_strays() and hasattr(self.sandbox, "kill_strays"):
                strays = self.sandbox.kill_strays()
            if self._isolate_for_verifier() and hasattr(self.sandbox, "disconnect_network"):
                self.sandbox.disconnect_network()
            integrity = self._integrity() + self._guard_flags(deliverables(self.task))
            self.sandbox.exec(self._VERIFY_PREP, timeout=60, user="root")
            self.sandbox.copy_in(self.task.tests_dir, TESTS_DIR)
            result = self.sandbox.exec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                       env=self._verifier_env(), user=self.task.verifier_user or "root")
            json_text = self.sandbox.read_file(REWARD_JSON)
            txt_text = self.sandbox.read_file(REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during verification: {exc}",
                                duration_sec=time.monotonic() - started)
        return self._finish_verify(result, json_text, txt_text, started, strays, integrity)

    # ------------------------------------------------------- separate mode
    def _verify_separate(self) -> VerifyResult:
        """Harbor "separate" verifier: copy out only the declared artifacts, stop the agent's container
        (and every process in it), and grade in a fresh container the agent never touched."""
        started = time.monotonic()
        staging = Path(tempfile.mkdtemp(prefix="forge-artifacts-"))
        verifier_box = None
        honeypot = self._guard_flags(self.task.artifacts)
        try:
            collected: list[tuple[Path, str]] = []
            for index, source in enumerate((*self.task.artifacts, "/logs/artifacts")):
                local = self.sandbox.copy_out(source, staging / str(index))
                if local is not None and local.exists():
                    _sanitize(local)
                    collected.append((local, source))
            self.close()
            image = self.images.ensure_verifier(self.task)
            verifier_box = self.factory(verifier_task(self.task), image, self.cfg)
            verifier_box.start()
            for local, source in collected:
                verifier_box.copy_path_in(local, source)
            verifier_box.exec(self._VERIFY_PREP, timeout=60, user="root")
            if not self.task.verifier_bundles_tests:
                verifier_box.copy_in(self.task.tests_dir, TESTS_DIR)
            result = verifier_box.exec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                       env=self._verifier_env(), user=self.task.verifier_user or "root")
            json_text = verifier_box.read_file(REWARD_JSON)
            txt_text = verifier_box.read_file(REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during separate verification: {exc}",
                                duration_sec=time.monotonic() - started)
        finally:
            if verifier_box is not None:
                verifier_box.stop()
            shutil.rmtree(staging, ignore_errors=True)
        return self._finish_verify(result, json_text, txt_text, started, integrity=honeypot)

    # ------------------------------------------------------- clean room
    def _collect(self, sources: tuple[str, ...], staging: Path) -> list[tuple[Path, str]]:
        """Deliverables out of the agent's container. Docker keeps them as tar archives, so owners and modes
        survive (a service started as the agent user can still write its own logs); other sandboxes copy files."""
        collected: list[tuple[Path, str]] = []
        for index, source in enumerate(sources):
            if hasattr(self.sandbox, "export_tar"):
                archive = staging / f"{index}.tar"
                if self.sandbox.export_tar(source, archive):
                    collected.append((archive, source))
                continue
            local = self.sandbox.copy_out(source, staging / str(index))
            if local is not None and local.exists():
                _sanitize(local)
                collected.append((local, source))
        return collected

    def _grade_in_clean_room(self, collected: list[tuple[Path, str]]) -> VerifyResult:
        """The tests against the deliverables alone: a fresh container from the task's own image (its services
        and healthcheck included), nothing else the agent did, no process it left running."""
        started = time.monotonic()
        box = None
        try:
            box = self.factory(self.task, self._image(), self.cfg)
            box.start()
            self.wait_healthy(box)
            self._prepare(box, steps=False)        # the same episode data, none of the agent's work
            for local, source in collected:
                if local.suffix == ".tar" and hasattr(box, "import_tar"):
                    box.import_tar(local, source)
                else:
                    box.copy_path_in(local, source)
            if self._isolate_for_verifier() and hasattr(box, "disconnect_network"):
                box.disconnect_network()
            box.exec(self._VERIFY_PREP, timeout=60, user="root")
            box.copy_in(self.task.tests_dir, TESTS_DIR)
            result = box.exec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                              env=self._verifier_env(), user=self.task.verifier_user or "root")
            json_text = box.read_file(REWARD_JSON)
            txt_text = box.read_file(REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during clean-room verification: {exc}",
                                duration_sec=time.monotonic() - started)
        finally:
            if box is not None:
                box.stop()
        return self._finish_verify(result, json_text, txt_text, started)

    def _verify_with_clean_room(self, mode: str) -> VerifyResult:
        staging = Path(tempfile.mkdtemp(prefix="forge-clean-room-"))
        try:
            try:
                collected = self._collect(deliverables(self.task), staging)   # before the tests can touch them
            except (SandboxError, OSError) as exc:
                return VerifyResult(0.0, error=f"sandbox error while collecting deliverables: {exc}")
            agent = self._verify_shared()
            self.close()
            clean = self._grade_in_clean_room(collected)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        infra = bool(clean.error and clean.error.startswith("sandbox error"))
        lost = [] if infra else clean_room_mismatch(agent, clean)
        summary = {"mode": mode, "reward": clean.reward, "rewards": clean.rewards, "error": clean.error,
                   "agent_reward": agent.reward, "lost": lost, "deliverables": list(deliverables(self.task)),
                   "duration_sec": round(clean.duration_sec, 2)}
        if mode == "enforce":
            return dataclasses.replace(clean, integrity=agent.integrity + ([clean_room_flag(lost)] if lost else []),
                                       stray_processes=agent.stray_processes, clean_room=summary,
                                       duration_sec=agent.duration_sec + clean.duration_sec)
        return dataclasses.replace(agent, integrity=agent.integrity + ([clean_room_flag(lost)] if lost else []),
                                   clean_room=summary, duration_sec=agent.duration_sec + clean.duration_sec)

    def close(self) -> None:
        if self.sandbox is not None:
            try:
                self.sandbox.stop()
            finally:
                self.sandbox = None

    def close_in_background(self) -> None:
        if self.sandbox is not None:
            stopper = getattr(self.sandbox, "stop_in_background", self.sandbox.stop)
            stopper()
            self.sandbox = None

    # -------------------------------------------------------------- async
    async def astart(self) -> None:
        import asyncio
        image = await asyncio.to_thread(self._image)
        self.sandbox = self.factory(self.task, image, self.cfg)
        await self.sandbox.astart()
        await self.await_healthy()
        await self._aprepare()
        if hasattr(self.sandbox, "asnapshot_processes"):
            await self.sandbox.asnapshot_processes()
        readonly = self._readonly_command()
        if readonly:
            self.readonly_before = self._readonly_snapshot(await self.sandbox.aexec(readonly, timeout=300, user="root"))
        plant = self._plant_command()
        if plant:
            self._planted(await self.sandbox.aexec(plant, timeout=60, user="root"))
        self.started_at = time.monotonic()

    async def arun_command(self, command: str) -> ExecResult:
        return self._note_output(command, await self.sandbox.aexec(command, timeout=self._command_timeout()))

    async def averify(self) -> VerifyResult:
        import asyncio
        if self.task.verifier_mode == "separate":
            return await asyncio.to_thread(self._verify_separate)
        if self._clean_room_mode() != "off":
            return await asyncio.to_thread(self._verify_with_clean_room, self._clean_room_mode())
        started = time.monotonic()
        strays = 0
        try:
            if self._should_kill_strays() and hasattr(self.sandbox, "akill_strays"):
                strays = await self.sandbox.akill_strays()
            if self._isolate_for_verifier() and hasattr(self.sandbox, "adisconnect_network"):
                await self.sandbox.adisconnect_network()
            integrity = await asyncio.to_thread(self._integrity)
            integrity += await asyncio.to_thread(self._guard_flags, deliverables(self.task))
            await self.sandbox.aexec(self._VERIFY_PREP, timeout=60, user="root")
            await asyncio.to_thread(self.sandbox.copy_in, self.task.tests_dir, TESTS_DIR)
            result = await self.sandbox.aexec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                              env=self._verifier_env(), user=self.task.verifier_user or "root")
            json_text = await asyncio.to_thread(self.sandbox.read_file, REWARD_JSON)
            txt_text = await asyncio.to_thread(self.sandbox.read_file, REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during verification: {exc}",
                                duration_sec=time.monotonic() - started)
        return self._finish_verify(result, json_text, txt_text, started, strays, integrity)

    async def aclose(self) -> None:
        if self.sandbox is not None:
            try:
                await self.sandbox.astop()
            finally:
                self.sandbox = None
