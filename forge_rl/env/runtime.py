"""One task episode inside a sandbox: agent commands, oracle, and verification.

Shared by validation, evaluation, warm-up data collection and GRPO training, so
every phase grades tasks exactly the same way (Harbor semantics).
"""
from __future__ import annotations

import json
import math
import shlex
import shutil
import stat
import tempfile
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

    def to_dict(self) -> dict[str, Any]:
        return {"reward": self.reward, "raw_reward": self.raw_reward, "rewards": self.rewards,
                "exit_code": self.exit_code, "output_tail": self.output[-4000:],
                "error": self.error, "duration_sec": round(self.duration_sec, 2),
                "stray_processes": self.stray_processes}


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


def docker_factory(task: Task, image: str, cfg: ForgeConfig) -> DockerSandbox:
    sb = cfg.sandbox
    network = "no-network" if sb.network == "none" else task.network
    return DockerSandbox(
        image, docker_bin=sb.docker_bin, cpus=task.cpus or sb.default_cpus,
        memory_mb=task.memory_mb or sb.default_memory_mb, pids_limit=sb.pids_limit,
        network=network, workdir=task.workdir, env=task.env, gpus=task.gpus,
        user=task.agent_user or sb.default_user, name_hint=task.id, security=sb.security,
        storage_mb=sb.storage_mb or None)


class TaskRuntime:
    def __init__(self, task: Task, cfg: ForgeConfig, images: ImageCache | None = None,
                 sandbox_factory: SandboxFactory | None = None):
        self.task = task
        self.cfg = cfg
        self.images = images or ImageCache(cfg.sandbox.docker_bin)
        self.factory = sandbox_factory or docker_factory
        self.sandbox: Any = None
        self.started_at: float | None = None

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

    _VERIFY_PREP = f"rm -f {REWARD_TXT} {REWARD_JSON}; mkdir -p /logs/verifier; chmod 777 /logs/verifier"

    def _should_kill_strays(self) -> bool:
        keep = self.task.metadata.get("forge_keep_processes", False)
        return self.cfg.sandbox.stop_agent_processes and not keep

    def _verify_command(self) -> str:
        return f"bash {TESTS_DIR}/test.sh"

    def _finish_verify(self, result: ExecResult, json_text: str | None, txt_text: str | None,
                       started: float, strays: int = 0) -> VerifyResult:
        raw, values, error = parse_reward(json_text, txt_text)
        if result.timed_out:
            error = f"verifier timed out after {int(self.task.verifier_timeout_sec)}s" + (
                f" ({error})" if raw is None else "")
        reward = 0.0 if raw is None else min(1.0, max(0.0, raw))
        return VerifyResult(reward=reward, raw_reward=raw, rewards=values, exit_code=result.exit_code,
                            output=result.output[-20000:], error=error if raw is None or result.timed_out else None,
                            duration_sec=time.monotonic() - started, stray_processes=strays)

    # --------------------------------------------------------------- sync
    def start(self) -> None:
        self.sandbox = self.factory(self.task, self._image(), self.cfg)
        self.sandbox.start()
        self.started_at = time.monotonic()

    def run_command(self, command: str) -> ExecResult:
        """Agent-phase command (runs as the agent user, with the per-command and episode time limits)."""
        return self.sandbox.exec(command, timeout=self._command_timeout())

    def run_oracle(self) -> ExecResult:
        self.sandbox.copy_in(self.task.solution_dir, SOLUTION_DIR)
        timeout = self.task.agent_timeout_sec or 1800.0
        return self.sandbox.exec(f"bash {shlex.quote(SOLUTION_DIR + '/solve.sh')}", timeout=timeout,
                                 env=self.task.solution_env)

    def verify(self) -> VerifyResult:
        if self.task.verifier_mode == "separate":
            return self._verify_separate()
        started = time.monotonic()
        strays = 0
        try:
            if self._should_kill_strays() and hasattr(self.sandbox, "kill_strays"):
                strays = self.sandbox.kill_strays()
            self.sandbox.exec(self._VERIFY_PREP, timeout=60, user="root")
            self.sandbox.copy_in(self.task.tests_dir, TESTS_DIR)
            result = self.sandbox.exec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                       env=self.task.verifier_env, user=self.task.verifier_user or "root")
            json_text = self.sandbox.read_file(REWARD_JSON)
            txt_text = self.sandbox.read_file(REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during verification: {exc}",
                                duration_sec=time.monotonic() - started)
        return self._finish_verify(result, json_text, txt_text, started, strays)

    # ------------------------------------------------------- separate mode
    def _verify_separate(self) -> VerifyResult:
        """Harbor "separate" verifier: copy out only the declared artifacts, stop the agent's container
        (and every process in it), and grade in a fresh container the agent never touched."""
        started = time.monotonic()
        staging = Path(tempfile.mkdtemp(prefix="forge-artifacts-"))
        verifier_box = None
        try:
            collected: list[tuple[Path, str]] = []
            for index, source in enumerate((*self.task.artifacts, "/logs/artifacts")):
                local = self.sandbox.copy_out(source, staging / str(index))
                if local is not None and local.exists():
                    _sanitize(local)
                    collected.append((local, source))
            self.close()
            image = self.images.ensure_verifier(self.task)
            verifier_box = self.factory(self.task, image, self.cfg)
            verifier_box.start()
            for local, source in collected:
                verifier_box.copy_path_in(local, source)
            verifier_box.exec(self._VERIFY_PREP, timeout=60, user="root")
            if not self.task.verifier_bundles_tests:
                verifier_box.copy_in(self.task.tests_dir, TESTS_DIR)
            result = verifier_box.exec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                       env=self.task.verifier_env, user=self.task.verifier_user or "root")
            json_text = verifier_box.read_file(REWARD_JSON)
            txt_text = verifier_box.read_file(REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during separate verification: {exc}",
                                duration_sec=time.monotonic() - started)
        finally:
            if verifier_box is not None:
                verifier_box.stop()
            shutil.rmtree(staging, ignore_errors=True)
        return self._finish_verify(result, json_text, txt_text, started)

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
        self.started_at = time.monotonic()

    async def arun_command(self, command: str) -> ExecResult:
        return await self.sandbox.aexec(command, timeout=self._command_timeout())

    async def averify(self) -> VerifyResult:
        import asyncio
        if self.task.verifier_mode == "separate":
            return await asyncio.to_thread(self._verify_separate)
        started = time.monotonic()
        strays = 0
        try:
            if self._should_kill_strays() and hasattr(self.sandbox, "akill_strays"):
                strays = await self.sandbox.akill_strays()
            await self.sandbox.aexec(self._VERIFY_PREP, timeout=60, user="root")
            await asyncio.to_thread(self.sandbox.copy_in, self.task.tests_dir, TESTS_DIR)
            result = await self.sandbox.aexec(self._verify_command(), timeout=self.task.verifier_timeout_sec,
                                              env=self.task.verifier_env, user=self.task.verifier_user or "root")
            json_text = await asyncio.to_thread(self.sandbox.read_file, REWARD_JSON)
            txt_text = await asyncio.to_thread(self.sandbox.read_file, REWARD_TXT)
        except (SandboxError, OSError) as exc:
            return VerifyResult(0.0, error=f"sandbox error during verification: {exc}",
                                duration_sec=time.monotonic() - started)
        return self._finish_verify(result, json_text, txt_text, started, strays)

    async def aclose(self) -> None:
        if self.sandbox is not None:
            try:
                await self.sandbox.astop()
            finally:
                self.sandbox = None
