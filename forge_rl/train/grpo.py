"""Multi-turn GRPO with TRL: the agent acts in Docker, the task's tests give the reward."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

from ..agent.tools import build_messages
from ..config import ForgeConfig, world_size
from ..env.docker import ImageCache
from ..tasks.model import Task
from .terminal_env import make_terminal_env


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = [p for p in output_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return max(checkpoints, key=lambda p: int(p.name.split("-")[-1]), default=None)


def build_grpo_args(cfg: ForgeConfig, output_dir: Path) -> dict[str, Any]:
    t = cfg.train
    world = world_size()
    generation_batch = t.prompts_per_step * t.num_generations
    micro = max(1, t.micro_batch_size)
    accumulation = max(1, math.ceil(generation_batch / (micro * world)))
    args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": t.learning_rate,
        "max_steps": t.max_steps,
        "num_generations": t.num_generations,
        "per_device_train_batch_size": micro,
        "gradient_accumulation_steps": accumulation,
        "max_completion_length": t.max_completion_length,
        "max_tool_calling_iterations": cfg.agent.max_turns,
        "temperature": cfg.agent.temperature,
        "chat_template_kwargs": cfg.chat_template_kwargs(),
        "use_vllm": t.use_vllm,
        "vllm_mode": t.vllm_mode,
        "vllm_gpu_memory_utilization": t.vllm_gpu_memory_utilization,
        "vllm_max_model_length": cfg.model.max_model_len,
        "gradient_checkpointing": t.gradient_checkpointing,
        "mask_truncated_completions": t.mask_truncated_completions,
        "bf16": True,
        "logging_steps": 1,
        "save_steps": t.save_steps,
        "save_strategy": "steps",
        "report_to": t.report_to,
        "seed": t.seed,
        "remove_unused_columns": False,
        "log_completions": False,
    }
    if t.beta is not None:
        args["beta"] = t.beta
    args.update(t.trl_args)
    return args


def _filter_fields(config_cls: type, values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    names = {f.name for f in dataclasses.fields(config_cls)}
    kept = {k: v for k, v in values.items() if k in names}
    return kept, sorted(set(values) - names)


def _bf16_supported() -> bool:
    try:
        import torch  # noqa: PLC0415
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:  # noqa: BLE001
        return False


def train_grpo(cfg: ForgeConfig, tasks: list[Task], model_path: str, output_dir: Path,
               images: ImageCache | None = None, log=print) -> Path:
    """Train a LoRA adapter on top of `model_path`. Returns the final adapter directory."""
    try:
        from datasets import Dataset  # noqa: PLC0415
        from peft import LoraConfig  # noqa: PLC0415
        from trl import GRPOConfig, GRPOTrainer  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Training needs the extras: pip install 'terminal-forge-rl[train,vllm]'") from exc
    if not tasks:
        raise ValueError("no training tasks left after validation and calibration")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = images or ImageCache(cfg.sandbox.docker_bin)
    for task in tasks:                      # build every image up front, never inside a training step
        images.ensure(task)
    env_class = make_terminal_env({t.id: t for t in tasks}, cfg, images=images,
                                  rollout_log=output_dir / "rollouts.jsonl")
    rows = [{"prompt": build_messages(t, cfg.agent.system_prompt), "task_id": t.id} for t in tasks]
    # A step needs `prompts_per_step` distinct prompts; repeat a small task set to fill it.
    rows = rows * max(1, math.ceil(cfg.train.prompts_per_step / len(rows)))
    dataset = Dataset.from_list(rows)

    values = build_grpo_args(cfg, output_dir)
    if not _bf16_supported():
        values["bf16"] = False
    kept, dropped = _filter_fields(GRPOConfig, values)
    if dropped:
        log(f"[forge] this TRL version ignores: {', '.join(dropped)}")
    args = GRPOConfig(**kept)

    lora = cfg.train.lora
    peft_config = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                             target_modules=lora.target_modules, task_type="CAUSAL_LM") if lora.enabled else None
    trainer = GRPOTrainer(model=model_path, args=args, train_dataset=dataset,
                          environment_factory=env_class, peft_config=peft_config)
    resume = latest_checkpoint(output_dir)
    if resume:
        log(f"[forge] resuming from {resume}")
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)

    final = output_dir / "final"
    trainer.save_model(str(final))
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    return final
