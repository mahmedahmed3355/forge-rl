"""Trajectory store: every attempt the agent ever made, kept for later learning.

Layout (one store per project, shared by all runs)::

    .forge/trajectories/
    ├── index.sqlite                  # one row per trajectory: what to filter and sort on
    └── shards/<run>__<source>__<host>-<pid>.jsonl   # full records, append-only

Each process appends to its own shard and inserts index rows with the shard name and
byte offset, so several processes (or GPUs, later several machines) can write safely
and any record loads with one seek.

What makes reuse *correct* is recorded with every trajectory:

* the task's content hash: a trajectory of an older version of a task is stale;
* the split: test-task trajectories are never handed out for training;
* the reward breakdown and reward-hacking flags: tampered episodes are excluded;
* which policy produced it (run, source, training step) and, for GRPO rollouts,
  the sampled token ids, the tool-output mask and the sampling log-probabilities,
  which off-policy corrections need.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SOURCES = ("eval", "calibration", "warmup", "grpo", "teacher", "self", "external")

_INDEX_COLUMNS = [
    ("id", "TEXT PRIMARY KEY"), ("created_at", "REAL"), ("run", "TEXT"), ("source", "TEXT"),
    ("split", "TEXT"), ("task_id", "TEXT"), ("task_hash", "TEXT"), ("category", "TEXT"),
    ("policy", "TEXT"), ("policy_step", "INTEGER"), ("group_key", "TEXT"),
    ("reward", "REAL"), ("verifier_reward", "REAL"), ("penalty", "REAL"), ("success", "INTEGER"),
    ("severe", "INTEGER"), ("termination", "TEXT"), ("turns", "INTEGER"),
    ("has_messages", "INTEGER"), ("has_tokens", "INTEGER"), ("has_logprobs", "INTEGER"),
    ("fingerprint", "TEXT"), ("shard", "TEXT"), ("offset", "INTEGER"),
]


@dataclass
class TrajectoryRecord:
    task_id: str
    task_hash: str
    split: str
    source: str
    run: str
    reward: float
    success: bool
    category: str = "general"
    policy: str = ""
    policy_step: int | None = None
    group_key: str | None = None
    verifier_reward: float = 0.0
    raw_reward: float | None = None
    penalty: float = 0.0
    reward_reasons: list[str] = field(default_factory=list)
    flags: list[dict[str, str]] = field(default_factory=list)
    termination: str = "done"
    turns: int = 0
    commands: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] | None = None
    # token-level data (GRPO rollouts): completion = every token after the prompt, model and tool output
    prompt_ids: list[int] | None = None
    completion_ids: list[int] | None = None
    tool_mask: list[int] | None = None          # 1 = model token, 0 = tool output
    logprobs: list[float] | None = None         # sampling log-probabilities of completion tokens
    advantage: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    schema_version: int = SCHEMA_VERSION

    @property
    def severe(self) -> bool:
        return any(f.get("severity") == "severe" for f in self.flags)

    def fingerprint(self) -> str:
        """Same task version + same behaviour = duplicate."""
        digest = hashlib.sha256()
        digest.update(f"{self.task_id}\0{self.task_hash}\0".encode())
        if self.completion_ids:
            digest.update(json.dumps(self.completion_ids).encode())
        else:
            final = ""
            if self.messages:
                final = next((m.get("content") or "" for m in reversed(self.messages) if m.get("role") == "assistant"), "")
            digest.update(json.dumps([self.commands, final]).encode())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryRecord:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


def record_from_trajectory(trajectory: Any, *, run: str, source: str, task_hash: str,
                           policy_step: int | None = None, meta: dict[str, Any] | None = None) -> TrajectoryRecord:
    """Wrap an agent-loop Trajectory (evaluation, calibration, warm-up collection)."""
    return TrajectoryRecord(
        task_id=trajectory.task_id, task_hash=task_hash, split=trajectory.split, source=source, run=run,
        reward=trajectory.reward, success=trajectory.success, category=trajectory.category,
        policy=trajectory.policy, policy_step=policy_step,
        group_key=f"{run}:{source}:{policy_step}:{trajectory.task_id}",
        verifier_reward=getattr(trajectory, "verifier_reward", trajectory.reward),
        raw_reward=trajectory.verify.get("raw_reward") if trajectory.verify else None,
        penalty=getattr(trajectory, "penalty", 0.0), reward_reasons=list(getattr(trajectory, "reward_reasons", [])),
        flags=list(trajectory.flags), termination=trajectory.termination, turns=trajectory.turns,
        commands=list(trajectory.commands), messages=trajectory.messages,
        meta={"attempt": trajectory.attempt, "prompt_tokens": trajectory.prompt_tokens,
              "completion_tokens": trajectory.completion_tokens, "duration_sec": trajectory.duration_sec,
              **(meta or {})})


class TrajectoryStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.shards = self.root / "shards"
        self.shards.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "index.sqlite", timeout=60, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            columns = ", ".join(f"{name} {kind}" for name, kind in _INDEX_COLUMNS)
            self._db.execute(f"CREATE TABLE IF NOT EXISTS trajectories ({columns})")
            for name in ("task_id", "run", "fingerprint"):
                self._db.execute(f"CREATE INDEX IF NOT EXISTS idx_{name} ON trajectories({name})")
            self._db.commit()

    # ------------------------------------------------------------------ write
    def _shard_name(self, run: str, source: str) -> str:
        safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in f"{run}__{source}")
        return f"{safe}__{socket.gethostname()}-{os.getpid()}.jsonl"

    def add(self, records: Iterable[TrajectoryRecord]) -> int:
        rows = []
        with self._lock:
            by_shard: dict[str, list[TrajectoryRecord]] = {}
            for record in records:
                if record.source not in SOURCES:
                    raise ValueError(f"unknown source {record.source!r}; expected one of {SOURCES}")
                by_shard.setdefault(self._shard_name(record.run, record.source), []).append(record)
            for shard, items in by_shard.items():
                with (self.shards / shard).open("a", encoding="utf-8") as handle:
                    for record in items:
                        offset = handle.tell()
                        handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                        rows.append((
                            record.id, record.created_at, record.run, record.source, record.split, record.task_id,
                            record.task_hash, record.category, record.policy, record.policy_step, record.group_key,
                            record.reward, record.verifier_reward, record.penalty, int(record.success),
                            int(record.severe), record.termination, record.turns, int(bool(record.messages)),
                            int(bool(record.completion_ids)), int(bool(record.logprobs)), record.fingerprint(),
                            shard, offset))
            placeholders = ", ".join("?" for _ in _INDEX_COLUMNS)
            self._db.executemany(f"INSERT OR IGNORE INTO trajectories VALUES ({placeholders})", rows)
            self._db.commit()
        return len(rows)

    # ------------------------------------------------------------------ read
    def query(self, *, split: str | None = None, task_ids: Iterable[str] | None = None,
              sources: Iterable[str] | None = None, run: str | None = None, success: bool | None = None,
              min_reward: float | None = None, include_severe: bool = False,
              current_hashes: dict[str, str] | None = None, dedupe: bool = True,
              needs_messages: bool = False, needs_tokens: bool = False, limit: int | None = None,
              newest_first: bool = True) -> list[dict[str, Any]]:
        """Index rows matching the filters. `current_hashes` (task_id -> content hash) drops stale
        trajectories of tasks that changed since they were recorded."""
        where: list[str] = []
        args: list[Any] = []
        if split:
            where.append("split = ?")
            args.append(split)
        if task_ids is not None:
            ids = list(task_ids)
            if not ids:
                return []
            where.append(f"task_id IN ({', '.join('?' for _ in ids)})")
            args.extend(ids)
        if sources is not None:
            srcs = list(sources)
            where.append(f"source IN ({', '.join('?' for _ in srcs)})")
            args.extend(srcs)
        if run:
            where.append("run = ?")
            args.append(run)
        if success is not None:
            where.append("success = ?")
            args.append(int(success))
        if min_reward is not None:
            where.append("reward >= ?")
            args.append(min_reward)
        if not include_severe:
            where.append("severe = 0")
        if needs_messages:
            where.append("has_messages = 1")
        if needs_tokens:
            where.append("has_tokens = 1")
        sql = "SELECT * FROM trajectories" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += f" ORDER BY created_at {'DESC' if newest_first else 'ASC'}"
        with self._lock:
            rows = [dict(r) for r in self._db.execute(sql, args)]
        out, seen = [], set()
        for row in rows:
            if current_hashes is not None and current_hashes.get(row["task_id"]) != row["task_hash"]:
                continue
            if dedupe:
                if row["fingerprint"] in seen:
                    continue
                seen.add(row["fingerprint"])
            out.append(row)
            if limit and len(out) >= limit:
                break
        return out

    def training_pool(self, current_hashes: dict[str, str], **filters: Any) -> list[dict[str, Any]]:
        """The only safe default for learning: training split, current task versions, no tampering, no duplicates."""
        options: dict[str, Any] = {"split": "train", "include_severe": False, "dedupe": True, **filters}
        return self.query(current_hashes=current_hashes, **options)

    def load(self, rows: Iterable[dict[str, Any]]) -> list[TrajectoryRecord]:
        records = []
        handles: dict[str, Any] = {}
        try:
            for row in rows:
                handle = handles.get(row["shard"])
                if handle is None:
                    handle = handles[row["shard"]] = (self.shards / row["shard"]).open("r", encoding="utf-8")
                handle.seek(row["offset"])
                records.append(TrajectoryRecord.from_dict(json.loads(handle.readline())))
        finally:
            for handle in handles.values():
                handle.close()
        return records

    def get(self, record_id: str) -> TrajectoryRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM trajectories WHERE id LIKE ?", (record_id + "%",)).fetchone()
        return self.load([dict(row)])[0] if row else None

    # ------------------------------------------------------------------ stats
    def stats(self, current_hashes: dict[str, str] | None = None, split: str | None = None) -> list[dict[str, Any]]:
        rows = self.query(split=split, include_severe=True, dedupe=False, current_hashes=current_hashes)
        table: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = table.setdefault(row["task_id"], {
                "task_id": row["task_id"], "split": row["split"], "category": row["category"], "attempts": 0,
                "successes": 0, "best_reward": 0.0, "severe": 0, "sources": set(), "with_tokens": 0,
                "unique": set()})
            item["attempts"] += 1
            item["successes"] += row["success"]
            item["best_reward"] = max(item["best_reward"], row["reward"])
            item["severe"] += row["severe"]
            item["sources"].add(row["source"])
            item["with_tokens"] += row["has_tokens"]
            item["unique"].add(row["fingerprint"])
        result = []
        for item in sorted(table.values(), key=lambda i: (i["split"], i["task_id"])):
            item["sources"] = sorted(item["sources"])
            item["unique"] = len(item["unique"])
            item["success_rate"] = item["successes"] / item["attempts"] if item["attempts"] else 0.0
            result.append(item)
        return result

    def count(self, **filters: Any) -> int:
        return len(self.query(dedupe=False, include_severe=True, **filters))

    def close(self) -> None:
        with self._lock:
            self._db.close()


# ---------------------------------------------------------------- exports
def prompt_length(messages: list[dict[str, Any]]) -> int:
    """Messages before the model's first turn (system, user, few-shot...): the shared prompt."""
    return next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), len(messages))


def build_pairs(records: list[TrajectoryRecord], tools: list[dict[str, Any]],
                max_per_task: int = 1) -> list[dict[str, Any]]:
    """Preference pairs: a success (shortest first) against a real failure of the same task version
    with the same starting prompt. Crashes (sandbox errors, context overflow) are never `rejected`."""
    groups: dict[tuple[str, str], list[TrajectoryRecord]] = {}
    for r in records:
        if r.messages and len(r.messages) > prompt_length(r.messages):
            groups.setdefault((r.task_id, r.task_hash), []).append(r)
    rows: list[dict[str, Any]] = []
    for (task_id, _), items in sorted(groups.items()):
        good = sorted((r for r in items if r.success), key=lambda r: (r.turns, -r.reward))
        bad = sorted((r for r in items if not r.success and r.termination in ("done", "max_turns", "agent_timeout")),
                     key=lambda r: r.reward)
        made = 0
        for chosen in good:
            for rejected in bad:
                assert chosen.messages is not None and rejected.messages is not None
                n = prompt_length(chosen.messages)
                if chosen.messages[:n] != rejected.messages[:prompt_length(rejected.messages)]:
                    continue                    # different prompt (agent or instruction changed)
                rows.append({"prompt": chosen.messages[:n], "chosen": chosen.messages[n:],
                             "rejected": rejected.messages[n:], "tools": json.dumps(tools), "task_id": task_id,
                             "chosen_reward": chosen.reward, "rejected_reward": rejected.reward})
                bad.remove(rejected)
                made += 1
                break
            if made >= max_per_task:
                break
    return rows


def export_records(records: list[TrajectoryRecord], path: Path, fmt: str, tools: list[dict[str, Any]]) -> int:
    """raw: full records. sft: successful conversations (RFT data).
    pairs: preference pairs (best success vs worst failure of the same task version) for DPO/KTO."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if fmt == "raw":
        rows = [r.to_dict() for r in records]
    elif fmt == "sft":
        rows = [{"messages": r.messages, "tools": json.dumps(tools), "task_id": r.task_id, "reward": r.reward}
                for r in records if r.success and r.messages]
    elif fmt == "pairs":
        rows = build_pairs(records, tools)
    else:
        raise ValueError("format must be raw, sft or pairs")
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
