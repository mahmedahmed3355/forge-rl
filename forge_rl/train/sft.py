"""Warm-up: supervised fine-tuning on successful agent trajectories.

A small model that never solves a task gives GRPO nothing to learn from (every
rollout in a group scores 0, so every advantage is 0). Warm-up fixes that by
imitating successful episodes, collected either from a stronger teacher model
(any OpenAI-compatible endpoint) or from the base model's own lucky successes
(rejection sampling). Only trajectories that passed the real tests and carry
no severe reward-hacking flag are kept.
"""
from __future__ import annotations

import dataclasses
import gc
import json
from pathlib import Path
from typing import Any

from ..agent.hacking import is_severe
from ..agent.loop import Trajectory
from ..agent.tools import tool_schemas
from ..config import ForgeConfig


def select_examples(trajectories: list[Trajectory], max_per_task: int = 2) -> list[Trajectory]:
    """Successful, clean, shortest-first, at most `max_per_task` per task."""
    chosen: dict[str, list[Trajectory]] = {}
    for t in sorted(trajectories, key=lambda t: (t.task_id, t.turns)):
        if not t.success or is_severe(t.flags) or t.termination != "done":
            continue
        bucket = chosen.setdefault(t.task_id, [])
        if len(bucket) < max_per_task:
            bucket.append(t)
    return [t for bucket in chosen.values() for t in bucket]


def to_sft_rows(trajectories: list[Trajectory], chat_template_kwargs: dict[str, Any],
                tools_spec: list[Any] | None = None) -> list[dict[str, Any]]:
    """tools_spec: the agent's tool schemas (Agent.tool_schemas()) or tool names."""
    schemas = tools_spec or []
    if not schemas or isinstance(schemas[0], str):
        schemas = tool_schemas(schemas or None)
    tools = json.dumps(schemas)
    rows = []
    for t in trajectories:
        messages = []
        for m in t.messages:
            item = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                item["tool_calls"] = [{"type": "function", "function": {
                    "name": c["function"]["name"], "arguments": c["function"]["arguments"]}} for c in m["tool_calls"]]
            if m["role"] == "tool":
                item["name"] = m.get("name", "run_command")
            messages.append(item)
        row: dict[str, Any] = {"messages": messages, "tools": tools}
        if chat_template_kwargs:
            row["chat_template_kwargs"] = chat_template_kwargs
        rows.append(row)
    return rows


def run_sft(cfg: ForgeConfig, rows: list[dict[str, Any]], model_path: str, output_dir: Path, log=print) -> Path:
    """Train a LoRA adapter with TRL's SFTTrainer; returns the adapter directory."""
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError("Warm-up needs the extras: pip install 'terminal-forge-rl[train]'") from exc
    if not rows:
        raise ValueError("no successful trajectories to imitate")
    w = cfg.warmup
    lora = cfg.train.lora
    dataset = Dataset.from_list(rows)
    peft_config = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                             target_modules=lora.target_modules, task_type="CAUSAL_LM")
    names = {f.name for f in dataclasses.fields(SFTConfig)}

    def make_args(assistant_only: bool) -> Any:
        values: dict[str, Any] = dict(output_dir=str(output_dir), num_train_epochs=w.epochs, learning_rate=w.learning_rate,
                      per_device_train_batch_size=w.batch_size,
                      gradient_accumulation_steps=w.gradient_accumulation_steps, max_length=w.max_length,
                      assistant_only_loss=assistant_only, gradient_checkpointing=True, logging_steps=1,
                      save_strategy="no", report_to=cfg.train.report_to, seed=cfg.train.seed,
                      bf16=_bf16())
        return SFTConfig(**{k: v for k, v in values.items() if k in names})

    try:
        trainer = SFTTrainer(model=model_path, args=make_args(w.assistant_only_loss), train_dataset=dataset,
                             peft_config=peft_config)
    except (ValueError, RuntimeError) as exc:
        if not w.assistant_only_loss:
            raise
        log(f"[forge] assistant-only loss is not supported by this chat template ({exc}); "
            "training on the full conversation instead")
        trainer = SFTTrainer(model=model_path, args=make_args(False), train_dataset=dataset, peft_config=peft_config)
    trainer.train()
    adapter = output_dir / "adapter"
    trainer.save_model(str(adapter))
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    del trainer
    _free()
    return adapter


def merge_adapter(base_model: str, adapter: Path, output: Path) -> Path:
    """Fold a LoRA adapter into the base weights (GRPO then trains a fresh LoRA on top)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16 if _bf16() else torch.float32)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output))
    AutoTokenizer.from_pretrained(base_model).save_pretrained(str(output))
    del model, merged
    _free()
    return output


def _bf16() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


def _free() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
