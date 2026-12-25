"""`forge serve-mcp`: a project's tasks as an MCP server, so any agent (Claude Code, Cursor, an agent
framework...) can be measured on them with forge's own sandbox and grading.

The agent never touches the host. It starts a task, works through the same tools forge's own agent uses
(run_command, read_file, write_file, or the project's agent.tools), each call running in the task's
container, and submits. forge grades the episode exactly as `forge eval` does: the task's verifier, the
clean room, honeypots, read-only files, the integrity check and the command scan, and records the
trajectory in the format `forge eval` writes.

    forge serve-mcp --project ~/crossstack-bench --name claude-code
    claude mcp add crossstack -- forge serve-mcp --project ~/crossstack-bench --name claude-code

Fair numbers: every start_task is an attempt. A session that is never submitted is graded as it is when
the server stops, and `results` reports each task's first attempt (pass@1) next to the best one, so
retrying after seeing a score cannot raise pass@1.

The protocol part is a small JSON-RPC 2.0 server over stdio (newline-delimited messages, as MCP's stdio
transport specifies) with the standard library only: initialize, ping, tools/list and tools/call.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from . import __version__
from .config import ForgeConfig
from .env.docker import ImageCache, SandboxError
from .env.runtime import SandboxFactory
from .tasks.model import Task

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
EXTERNAL_TOOLS = ["run_command", "read_file", "write_file"]
INSTRUCTIONS = """Tasks from a forge-rl project, each in its own sandboxed Linux container.
1. list_tasks, then start_task(task_id): you get a session id and the task's instruction.
2. Work only through run_command / read_file / write_file with that session id; nothing runs on the host.
3. submit(session) when you are done: forge runs the hidden tests and returns the score.
Every start_task counts as an attempt; results reports each task's first attempt."""


class ServerError(Exception):
    """A tool call that cannot be done; shown to the agent as a tool error."""


@dataclass
class Session:
    id: str
    task: Task
    episode: Any                       # agent.loop._Episode
    started: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Sessions:
    """The tasks, the open sessions and the record of graded attempts."""

    def __init__(self, cfg: ForgeConfig, tasks: list[Task], *, name: str, record: Path,
                 max_sessions: int = 2, images: ImageCache | None = None,
                 sandbox_factory: SandboxFactory | None = None):
        from .agents import load_agent
        from .reward import load_shaping
        if not cfg.agent.tools:             # an outside agent needs more than a shell
            cfg.agent.tools = list(EXTERNAL_TOOLS)
        self.cfg = cfg
        self.tasks = {t.id: t for t in tasks}
        self.name = name
        self.record = record
        self.max_sessions = max(1, max_sessions)
        self.images = images or ImageCache(cfg.sandbox.docker_bin)
        self.factory = sandbox_factory
        self.agent = load_agent(cfg)
        self.tools = self.agent.tools_by_name()
        self.shaping = load_shaping(cfg.reward.shaping)
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ tools
    def list_tasks(self) -> list[dict[str, Any]]:
        return [{"task_id": t.id, "split": t.split, "difficulty": t.difficulty, "tier": t.tier,
                 "domains": list(t.domains), "milestones": list(t.milestones),
                 "time_limit_sec": t.agent_timeout_sec} for t in self.tasks.values()]

    def start(self, task_id: str) -> dict[str, Any]:
        from .agent.loop import _Episode
        task = self.tasks.get(task_id)
        if task is None:
            raise ServerError(f"no task {task_id!r}; list_tasks shows the tasks")
        with self.lock:
            if len(self.sessions) >= self.max_sessions:
                raise ServerError(f"{len(self.sessions)} session(s) already open (the limit is "
                                  f"{self.max_sessions}): submit one first")
            attempt = self._attempts(task_id)
            session = Session(uuid.uuid4().hex[:12], task, None)
            self.sessions[session.id] = session
        try:
            self.images.ensure(task)
            episode = _Episode(task, attempt, self.cfg, self.images, self.factory, self.agent, self.shaping)
            episode.start()
            if episode.termination:
                raise ServerError(f"the task's container did not start: {episode.error}")
        except (ServerError, SandboxError, OSError) as exc:
            with self.lock:
                self.sessions.pop(session.id, None)
            raise ServerError(str(exc)[-2000:]) from exc
        session.episode = episode
        return {"session": session.id, "task_id": task.id, "attempt": attempt, "instruction": task.instruction,
                "workdir": task.workdir, "time_limit_sec": task.agent_timeout_sec,
                "tools": [n for n in self.tools], "max_calls": self.agent.max_turns}

    def call(self, session_id: str, tool: str, arguments: dict[str, Any]) -> str:
        session = self._session(session_id)
        with session.lock:
            episode = session.episode
            if episode.termination:
                return f"this episode is over ({episode.termination}); call submit"
            call = {"id": f"call_{len(episode.commands)}", "type": "function",
                    "function": {"name": tool, "arguments": arguments}}
            # The conversation as forge's own agent would have it (for forge traj and forge import).
            episode.messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            before = len(episode.messages)
            episode.execute([call])
            if len(episode.messages) > before:
                return str(episode.messages[-1].get("content", ""))
            return f"this episode is over ({episode.termination}); call submit"

    def submit(self, session_id: str) -> dict[str, Any]:
        session = self._session(session_id)
        with session.lock:
            with self.lock:
                self.sessions.pop(session.id, None)
            return self._grade(session)

    def results(self) -> dict[str, Any]:
        """pass@1 (each task's first attempt) and best, for this server's name."""
        rows = [r for r in self._read() if r.get("policy") == self.name]
        by_task: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_task.setdefault(row["task_id"], []).append(row)
        tasks = {}
        for task_id, attempts in sorted(by_task.items()):
            attempts.sort(key=lambda r: r.get("attempt", 0))
            tasks[task_id] = {"attempts": len(attempts), "first": attempts[0].get("success", False),
                              "first_reward": attempts[0].get("reward", 0.0),
                              "best_reward": max(r.get("reward", 0.0) for r in attempts),
                              "flagged": sum(1 for r in attempts if r.get("penalty", 0.0) > 0)}
        n = len(tasks)
        return {"agent": self.name, "tasks_tried": n, "tasks_available": len(self.tasks),
                "pass@1": round(sum(t["first"] for t in tasks.values()) / n, 4) if n else None,
                "mean_first_reward": round(sum(t["first_reward"] for t in tasks.values()) / n, 4) if n else None,
                "tasks": tasks, "record": str(self.record)}

    def close(self) -> None:
        """Grade every session still open (an unsubmitted attempt still counts)."""
        with self.lock:
            left = list(self.sessions.values())
            self.sessions.clear()
        for session in left:
            if session.episode is not None:
                try:
                    self._grade(session, termination="not_submitted")
                except Exception as exc:   # the server is stopping: never hang on one container
                    print(f"[forge] could not grade {session.task.id}: {exc}", file=sys.stderr)

    # ---------------------------------------------------------------- helpers
    def _session(self, session_id: str) -> Session:
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None or session.episode is None:
            raise ServerError(f"no open session {session_id!r} (start_task gives one; a submitted session "
                              "is closed)")
        return session

    def _grade(self, session: Session, termination: str | None = None) -> dict[str, Any]:
        episode = session.episode
        if termination:
            episode.finish(termination)
        verdict = episode.grade()
        trajectory = episode.to_trajectory(verdict, self.name, self.cfg.eval.success_threshold)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        with self.record.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(trajectory.to_dict(), ensure_ascii=False) + "\n")
        return {"task_id": trajectory.task_id, "attempt": trajectory.attempt, "success": trajectory.success,
                "reward": trajectory.reward, "tests_reward": trajectory.verifier_reward,
                "milestones": {k: v for k, v in (verdict.rewards or {}).items() if k != "reward"},
                "penalty": trajectory.penalty, "flags": sorted({f.get("rule", "?") for f in trajectory.flags}),
                "reasons": trajectory.reward_reasons, "calls": len(trajectory.commands),
                "duration_sec": trajectory.duration_sec, "error": trajectory.error}

    def _read(self) -> list[dict[str, Any]]:
        if not self.record.is_file():
            return []
        rows = []
        for line in self.record.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def _attempts(self, task_id: str) -> int:
        done = sum(1 for r in self._read() if r.get("policy") == self.name and r.get("task_id") == task_id)
        open_now = sum(1 for s in self.sessions.values() if s.task.id == task_id)
        return done + open_now


# ---------------------------------------------------------------------- MCP
def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


SESSION = {"type": "string", "description": "The session id start_task returned."}


def tool_list(sessions: Sessions) -> list[dict[str, Any]]:
    from .agent.tools import schema_for
    tools = [
        {"name": "list_tasks", "description": "The tasks you can start: id, difficulty, domains, milestones, "
                                              "time limit.", "inputSchema": _schema({}, [])},
        {"name": "start_task", "description": "Start a task in a fresh sandboxed container. Returns a session id "
                                              "and the instruction. Every start counts as an attempt.",
         "inputSchema": _schema({"task_id": {"type": "string"}}, ["task_id"])},
        {"name": "submit", "description": "Finish the session: forge runs the hidden tests and returns the "
                                          "score. The container is removed.",
         "inputSchema": _schema({"session": SESSION}, ["session"])},
        {"name": "results", "description": "pass@1 (each task's first attempt) and the best reward per task so "
                                           "far, for this agent name.", "inputSchema": _schema({}, [])},
    ]
    for tool in sessions.tools.values():
        fn = schema_for(tool)["function"]
        params = dict(fn.get("parameters") or {"type": "object", "properties": {}})
        properties = {"session": SESSION, **dict(params.get("properties") or {})}
        required = ["session", *[r for r in params.get("required") or [] if r != "session"]]
        tools.append({"name": tool.name, "description": f"{fn.get('description', '')} (inside the session's "
                                                         "container)",
                      "inputSchema": _schema(properties, required)})
    return tools


def call_tool(sessions: Sessions, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    """(text, is_error) for one tools/call."""
    try:
        if name == "list_tasks":
            return json.dumps(sessions.list_tasks(), indent=1), False
        if name == "start_task":
            started = sessions.start(str(arguments.get("task_id", "")))
            instruction = started.pop("instruction")
            return json.dumps(started, indent=1) + "\n\n# Instruction\n\n" + instruction, False
        if name == "submit":
            return json.dumps(sessions.submit(str(arguments.get("session", ""))), indent=1), False
        if name == "results":
            return json.dumps(sessions.results(), indent=1), False
        if name in sessions.tools:
            args = {k: v for k, v in arguments.items() if k != "session"}
            return sessions.call(str(arguments.get("session", "")), name, args), False
        return f"unknown tool {name!r}", True
    except ServerError as exc:
        return f"error: {exc}", True


def handle(sessions: Sessions, message: dict[str, Any]) -> dict[str, Any] | None:
    """One JSON-RPC message in, its response out (None for a notification)."""
    if "id" not in message:
        return None
    method, params, rid = message.get("method"), message.get("params") or {}, message["id"]
    if method == "initialize":
        asked = params.get("protocolVersion")
        result: dict[str, Any] = {
            "protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[1],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "forge-rl", "version": __version__},
            "instructions": INSTRUCTIONS}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tool_list(sessions)}
    elif method == "tools/call":
        text, error = call_tool(sessions, str(params.get("name", "")), dict(params.get("arguments") or {}))
        result = {"content": [{"type": "text", "text": text}], "isError": error}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve(sessions: Sessions, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
    """Read requests from stdin until it closes; answer on stdout. Anything else printed goes to stderr,
    so build logs can never corrupt the protocol stream."""
    out = stdout or sys.stdout
    source = stdin or sys.stdin
    saved = sys.stdout
    sys.stdout = sys.stderr
    try:
        for line in source:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None,
                                                   "error": {"code": -32700, "message": "parse error"}}
            else:
                try:
                    response = handle(sessions, message) if isinstance(message, dict) else None
                except Exception as exc:   # a bug must not kill the session of the client
                    response = {"jsonrpc": "2.0", "id": message.get("id"),
                                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}
            if response is not None:
                out.write(json.dumps(response, ensure_ascii=False) + "\n")
                out.flush()
    finally:
        sys.stdout = saved
        sessions.close()
