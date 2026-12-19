"""Test doubles: a scripted policy and an in-memory sandbox (no GPU, no Docker)."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, ClassVar

from forge_rl.agent.policies import PolicyReply
from forge_rl.env.docker import ExecResult

EXAMPLES = Path(__file__).resolve().parents[1] / "forge_rl" / "templates" / "examples"


def make_project(tmp_path: Path, tasks: dict[str, list[str]] | None = None) -> Path:
    """Copy example tasks into a fresh project. tasks = {"train": [...], "test": [...]} (default: all)."""
    for split in ("train", "test"):
        (tmp_path / "tasks" / split).mkdir(parents=True, exist_ok=True)
        for task in sorted((EXAMPLES / split).iterdir()):
            if tasks is None or task.name in tasks.get(split, []):
                shutil.copytree(task, tmp_path / "tasks" / split / task.name)
    return tmp_path


def call(command: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": "run_command", "arguments": {"command": command}}}


class ScriptedPolicy:
    """Replays a fixed list of commands per task (by matching words in the instruction)."""

    def __init__(self, scripts: dict[str, list[str]], name: str = "scripted"):
        self.scripts = scripts
        self.name = name
        self.temperature = 0.0
        self.adapter = None
        self.calls = 0

    def set_adapter(self, adapter: str | None) -> None:
        self.adapter = adapter

    def _script(self, conversation) -> list[str]:
        instruction = conversation[1]["content"]
        for key, commands in self.scripts.items():
            if key in instruction:
                return commands
        return []

    def generate(self, conversations, tools):
        self.calls += 1
        replies = []
        for conversation in conversations:
            done = sum(1 for m in conversation if m["role"] == "assistant" and m.get("tool_calls"))
            script = self._script(conversation)
            if done < len(script):
                replies.append(PolicyReply({"role": "assistant", "content": "", "tool_calls": [call(script[done])]},
                                           prompt_tokens=10, completion_tokens=5))
            else:
                replies.append(PolicyReply({"role": "assistant", "content": "Done."}, 10, 2))
        return replies

    def close(self) -> None:
        pass


class FakeSandbox:
    """Pretends to be a container. A task is 'solved' once a command contains the word SOLVE
    (or the oracle runs); the verifier then writes reward 1."""

    instances: ClassVar[list[FakeSandbox]] = []

    def __init__(self, task, image, cfg):
        self.task = task
        self.solved = False
        self.started = False
        self.commands: list[str] = []
        self.stopped = False
        self.reward_text: str | None = None
        FakeSandbox.instances.append(self)

    def start(self, timeout: float = 120) -> None:
        self.started = True

    def _exec(self, command: str, **_: Any) -> ExecResult:
        self.commands.append(command)
        if command.startswith("bash /tests/test.sh"):
            self.reward_text = "1" if self.solved else "0"
            return ExecResult(0, "tests ran", "", 0.01)
        if "solve.sh" in command or "SOLVE" in command:
            self.solved = True
        if command.startswith("rm -f /logs/verifier"):
            self.reward_text = None
        return ExecResult(0, f"ran: {command}", "", 0.01)

    def exec(self, command: str, timeout: float = 120, user=None, env=None, workdir=None) -> ExecResult:
        return self._exec(command)

    def copy_in(self, local_dir, remote_dir, timeout: float = 300) -> None:
        pass

    def copy_out(self, remote_path, local_dir, timeout: float = 300):
        local_dir.mkdir(parents=True, exist_ok=True)
        target = local_dir / remote_path.rstrip("/").split("/")[-1]
        target.write_text("SOLVED" if self.solved else "")
        return target

    def copy_path_in(self, local_path, remote_path, timeout: float = 300) -> None:
        if local_path.is_file() and local_path.read_text() == "SOLVED":
            self.solved = True

    def read_file(self, remote_path: str, timeout: float = 60):
        if remote_path.endswith("reward.txt"):
            return self.reward_text
        return None

    def stop(self) -> None:
        self.stopped = True

    def stop_in_background(self) -> None:
        self.stopped = True

    async def astart(self, timeout: float = 120) -> None:
        self.started = True

    async def aexec(self, command: str, timeout: float = 120, user=None, env=None, workdir=None) -> ExecResult:
        return self._exec(command)

    async def astop(self) -> None:
        self.stopped = True


class FakeImages:
    def ensure(self, task) -> str:
        return task.image_tag

    def ensure_verifier(self, task) -> str:
        return task.verifier_image_tag
