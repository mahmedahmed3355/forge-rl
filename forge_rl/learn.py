"""Learning from the trajectory store, without online RL.

    forge collect --teacher          a stronger model attempts the training tasks; every attempt is stored
    forge collect --model PATH       the same with a local model (self-play data)
    forge learn sft                  imitate the successful attempts (rejection-sampling fine-tuning / distillation)
    forge learn dpo                  prefer successful attempts over failed ones of the same task

Only the training split is ever used for learning, only current task versions (a task edited since an
attempt was recorded drops out), and never an attempt flagged for tampering with the grader.

Distilling from an API model: read the provider's terms first. Many forbid training other models on their
outputs; open-weight teachers with permissive licences are the safe choice.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

from .agent.loop import run_episodes
from .config import ForgeConfig
from .replay.store import TrajectoryStore, build_pairs, record_from_trajectory
from .tasks.loader import load_split
from .tasks.model import Task
from .tasks.validate import ValidationReport


class LearnError(RuntimeError):
    pass


def training_tasks(cfg: ForgeConfig, allow_unvalidated: bool = False) -> list[Task]:
    """Training tasks that passed `forge validate` (current versions)."""
    tasks, _ = load_split(cfg.train_dir, "train")
    report_path = cfg.cache_dir / "validation.json"
    if not report_path.is_file():
        if allow_unvalidated:
            return tasks
        raise LearnError("run `forge validate` first (or pass --allow-unvalidated)")
    report = ValidationReport.load(report_path)
    usable_ids = set(report.usable_ids("train", cfg.validation.allow_unverified))
    hashes = {v.task_id: v.content_hash for v in report.tasks if v.split == "train" and v.task_id in usable_ids}
    usable = [t for t in tasks if hashes.get(t.id) == t.content_hash]
    stale = [t.id for t in tasks if t.id in hashes and hashes[t.id] != t.content_hash]
    if stale and not allow_unvalidated:
        raise LearnError(f"tasks changed since validation: {', '.join(stale[:10])}; run `forge validate` again")
    return tasks if allow_unvalidated else usable


def current_hashes(cfg: ForgeConfig) -> dict[str, str]:
    out: dict[str, str] = {}
    for split, directory in (("train", cfg.train_dir), ("test", cfg.test_dir)):
        tasks, _ = load_split(directory, split)
        out.update({t.id: t.content_hash for t in tasks})
    return out


# ------------------------------------------------------------------ collect
def collect(cfg: ForgeConfig, policy: Any, tasks: list[Task], *, attempts: int, source: str,
            run: str | None = None, images: Any = None, sandbox_factory: Any = None, log=print) -> dict[str, Any]:
    if not tasks:
        raise LearnError("no training tasks to collect on")
    from .agents import load_agent
    run = run or time.strftime(f"collect-{source}-%Y%m%d-%H%M%S")
    store = TrajectoryStore(cfg.trajectory_store_dir)
    agent = load_agent(cfg)
    meta = {"policy": getattr(policy, "name", "?"), "agent": agent.describe()["agent"], "tools": agent.tool_names,
            "temperature": getattr(policy, "temperature", None)}
    solved: dict[str, int] = {}
    total = 0

    def sink(trajectory: Any) -> None:
        nonlocal total
        store.add([record_from_trajectory(trajectory, run=run, source=source, task_hash=trajectory.task_hash, meta=meta)])
        total += 1
        solved[trajectory.task_id] = solved.get(trajectory.task_id, 0) + int(trajectory.success)

    try:
        run_episodes([(t, a) for t in tasks for a in range(attempts)], policy, cfg, images=images,
                     sandbox_factory=sandbox_factory, on_done=sink, agent=agent)
    finally:
        store.close()
    summary = {"run": run, "source": source, "policy": meta["policy"], "tasks": len(tasks), "attempts": total,
               "successes": sum(solved.values()), "tasks_solved": sum(1 for v in solved.values() if v),
               "per_task": solved}
    log(f"[forge] {run}: {summary['successes']}/{total} successful attempts, "
        f"{summary['tasks_solved']}/{len(tasks)} tasks solved at least once")
    return summary


# -------------------------------------------------------------------- data
def _pool(cfg: ForgeConfig, sources: list[str] | None, **filters: Any) -> list[Any]:
    store = TrajectoryStore(cfg.trajectory_store_dir)
    try:
        rows = store.training_pool(current_hashes(cfg), sources=sources or cfg.learn.sources, needs_messages=True,
                                   **filters)
        return store.load(rows)
    finally:
        store.close()


def sft_dataset(cfg: ForgeConfig, sources: list[str] | None = None,
                max_per_task: int | None = None) -> tuple[list[dict[str, Any]], int]:
    """(SFT rows, number of tasks they cover)."""
    from .agents import load_agent
    from .train.sft import to_sft_rows
    limit = max_per_task or cfg.learn.max_per_task
    chosen: dict[str, list[Any]] = {}
    for record in sorted(_pool(cfg, sources, success=True), key=lambda r: (r.task_id, r.turns)):
        if record.termination != "done":
            continue
        bucket = chosen.setdefault(record.task_id, [])
        if len(bucket) < limit:
            bucket.append(record)
    examples = [r for bucket in chosen.values() for r in bucket]
    return to_sft_rows(examples, cfg.chat_template_kwargs(), load_agent(cfg).tool_schemas()), len(chosen)


def dpo_dataset(cfg: ForgeConfig, sources: list[str] | None = None, max_per_task: int | None = None) -> list[dict[str, Any]]:
    from .agents import load_agent
    rows = build_pairs(_pool(cfg, sources), load_agent(cfg).tool_schemas(), max_per_task or cfg.learn.max_per_task)
    kwargs = cfg.chat_template_kwargs()
    for row in rows:
        for key in ("prompt", "chosen", "rejected"):
            row[key] = [_clean(m) for m in row[key]]
        if kwargs:
            row["chat_template_kwargs"] = kwargs
    return rows


def _clean(message: dict[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
    if message.get("tool_calls"):
        item["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"],
                                                                "arguments": c["function"]["arguments"]}}
                              for c in message["tool_calls"]]
    if message["role"] == "tool":
        item["name"] = message.get("name", "run_command")
    return item


# ------------------------------------------------------------------- train
def learn_sft(cfg: ForgeConfig, model: str, out_dir: Path, *, sources: list[str] | None = None,
              max_per_task: int | None = None, merge: bool = False, log=print) -> dict[str, Any]:
    from .train.sft import merge_adapter, run_sft
    rows, n_tasks = sft_dataset(cfg, sources, max_per_task)
    if not rows:
        raise LearnError("no successful training-split attempts in the store; run `forge collect` first")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "data.jsonl", rows)
    log(f"[forge] SFT on {len(rows)} successful attempts of {n_tasks} task(s)")
    adapter = run_sft(cfg, rows, model, out_dir, log=log)
    return _finish(out_dir, "sft", model, adapter, len(rows), merge, merge_adapter)


def learn_dpo(cfg: ForgeConfig, model: str, out_dir: Path, *, sources: list[str] | None = None,
              max_per_task: int | None = None, merge: bool = False, log=print) -> dict[str, Any]:
    rows = dpo_dataset(cfg, sources, max_per_task)
    if not rows:
        raise LearnError("no task has both a successful and a failed training-split attempt in the store; "
                         "collect several attempts per task (forge collect --attempts 4)")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "data.jsonl", rows)
    log(f"[forge] DPO on {len(rows)} preference pair(s) from {len({r['task_id'] for r in rows})} task(s)")
    adapter = run_dpo(cfg, rows, model, out_dir, log=log)
    from .train.sft import merge_adapter
    return _finish(out_dir, "dpo", model, adapter, len(rows), merge, merge_adapter)


def run_dpo(cfg: ForgeConfig, rows: list[dict[str, Any]], model_path: str, output_dir: Path, log=print) -> Path:
    """LoRA DPO with TRL. The reference model is the base model (adapter disabled).

    Note: TRL's DPO scores whole completions, so tool-output tokens inside a multi-turn completion count in
    the log-ratios too. They are text both policies only read, which keeps the effect small, but SFT on
    successes (or GRPO, which masks them) is the cleaner signal when you have enough successes.
    """
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise RuntimeError("DPO needs the extras: pip install 'terminal-forge-rl[train]'") from exc
    from .train.sft import _bf16, _free
    lora, learn, warm = cfg.train.lora, cfg.learn, cfg.warmup
    names = {f.name for f in dataclasses.fields(DPOConfig)}
    values: dict[str, Any] = dict(output_dir=str(output_dir), num_train_epochs=learn.dpo_epochs,
                                  learning_rate=learn.dpo_learning_rate, beta=learn.dpo_beta,
                                  per_device_train_batch_size=warm.batch_size,
                                  gradient_accumulation_steps=warm.gradient_accumulation_steps,
                                  max_length=learn.dpo_max_length, gradient_checkpointing=True, logging_steps=1,
                                  save_strategy="no", report_to=cfg.train.report_to, seed=cfg.train.seed, bf16=_bf16())
    args = DPOConfig(**{k: v for k, v in values.items() if k in names})
    peft_config = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                             target_modules=lora.target_modules, task_type="CAUSAL_LM")
    keep = ("prompt", "chosen", "rejected", "tools", "chat_template_kwargs")
    dataset = Dataset.from_list([{k: row[k] for k in keep if k in row} for row in rows])
    trainer = DPOTrainer(model=model_path, args=args, train_dataset=dataset, peft_config=peft_config)
    trainer.train()
    adapter = output_dir / "adapter"
    trainer.save_model(str(adapter))
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    del trainer
    _free()
    return adapter


def _finish(out_dir: Path, method: str, model: str, adapter: Path, examples: int, merge: bool, merger) -> dict[str, Any]:
    summary: dict[str, Any] = {"method": method, "base_model": model, "adapter": str(adapter), "examples": examples,
                               "created_at": time.time()}
    if merge:
        summary["merged"] = str(merger(model, adapter, out_dir / "merged"))
    (out_dir / "learn.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
