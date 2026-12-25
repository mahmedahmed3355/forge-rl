"""Multi-turn GRPO with TRL: the agent acts in Docker, the task's tests give the reward."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

from ..config import ForgeConfig, world_size
from ..env.docker import ImageCache
from ..tasks.model import Task
from .terminal_env import make_terminal_env


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = [p for p in output_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return max(checkpoints, key=lambda p: int(p.name.split("-")[-1]), default=None)


def batch_plan(prompts_per_step: int, num_generations: int, micro_batch: int, world: int) -> dict[str, int]:
    """How TRL will batch one optimizer step.

    TRL (1.x) generates `per_device_train_batch_size * world_size * steps_per_generation` completions per
    step (steps_per_generation defaults to gradient_accumulation_steps) and requires that number to be a
    multiple of `num_generations`, because every prompt contributes one full group. We pick the smallest
    gradient accumulation that reaches `prompts_per_step` complete groups on this many processes.
    """
    micro = max(1, micro_batch)
    target = max(1, prompts_per_step) * num_generations
    accumulation = max(1, math.ceil(target / (micro * world)))
    while (micro * world * accumulation) % num_generations:
        accumulation += 1
    completions = micro * world * accumulation
    return {"per_device_train_batch_size": micro, "gradient_accumulation_steps": accumulation,
            "completions_per_step": completions, "prompts_per_step": completions // num_generations,
            "world_size": world}


def build_grpo_args(cfg: ForgeConfig, output_dir: Path, world: int | None = None) -> dict[str, Any]:
    t = cfg.train
    plan = batch_plan(t.prompts_per_step, t.num_generations, t.micro_batch_size, world or world_size())
    micro, accumulation = plan["per_device_train_batch_size"], plan["gradient_accumulation_steps"]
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
        import torch
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


def _diagnostics_callback(path: Path):
    """Per logging step: throughput (tokens/s) and peak GPU memory, appended to diagnostics.jsonl."""
    import time

    from transformers import TrainerCallback

    class Diagnostics(TrainerCallback):
        def __init__(self) -> None:
            self.last_time = time.monotonic()
            self.last_tokens = 0.0

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs or "num_tokens" not in logs:
                return
            now = time.monotonic()
            tokens = float(logs["num_tokens"])
            record: dict[str, Any] = {"step": state.global_step,
                                      "tokens_per_sec": round((tokens - self.last_tokens) / max(now - self.last_time, 1e-6), 1),
                                      "step_time_sec": logs.get("step_time")}
            self.last_time, self.last_tokens = now, tokens
            try:
                import torch
                if torch.cuda.is_available():
                    record["gpu_peak_memory_gb"] = round(max(torch.cuda.max_memory_allocated(i)
                                                             for i in range(torch.cuda.device_count())) / 2**30, 2)
                    record["gpu_reserved_gb"] = round(max(torch.cuda.memory_reserved(i)
                                                          for i in range(torch.cuda.device_count())) / 2**30, 2)
                    for i in range(torch.cuda.device_count()):
                        torch.cuda.reset_peak_memory_stats(i)
            except Exception:
                pass
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    return Diagnostics()


def train_grpo(cfg: ForgeConfig, tasks: list[Task], model_path: str, output_dir: Path,
               images: ImageCache | None = None, log=print, run_name: str | None = None,
               priors: dict[str, float] | None = None) -> Path:
    """Train a LoRA adapter on top of `model_path`. Returns the final adapter directory."""
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError("Training needs the extras: pip install 'terminal-forge-rl[train,vllm]'") from exc
    if not tasks:
        raise ValueError("no training tasks left after validation and calibration")

    output_dir.mkdir(parents=True, exist_ok=True)
    images = images or ImageCache(cfg.sandbox.docker_bin)
    for task in tasks:                      # build every image up front, never inside a training step
        images.ensure(task)
    from ..agents import load_agent
    agent = load_agent(cfg)                 # the same agent (prompt, tools, turns) evaluation uses
    if cfg.agent.context.compaction != "none":
        log("[forge] note: agent.context.compaction applies to evaluation and collected data, not to GRPO "
            "rollouts (TRL keeps the whole conversation); use agent.context.output_budget_chars to keep GRPO "
            "episodes inside max_completion_length")
    base = None
    if cfg.train.sampling == "balanced":
        from .sampling import balanced_weights, describe
        base = balanced_weights(tasks, cfg.train.sampling_shares)
        if not any(base.values()):
            raise ValueError("train.sampling_shares gives every training task weight 0")
        seen = describe(tasks, base)
        (output_dir / "sampling.json").write_text(json.dumps({**seen, "weights": base}, indent=1), encoding="utf-8")
        if len(set(base.values())) > 1:
            log(f"[forge] sampling: balanced over {seen['families']} task families; tasks {seen['tasks']}, "
                f"share of draws {seen['share']}")
        else:
            base = None                     # every task weighs the same: TRL's shuffle does that already
    curriculum = None
    if cfg.train.curriculum == "learnability":
        from .curriculum import Curriculum
        curriculum = Curriculum([t.id for t in tasks], priors, min_weight=cfg.train.curriculum_min_weight,
                                decay=cfg.train.curriculum_decay, log_path=output_dir / "curriculum.jsonl",
                                base=base)
    env_class = make_terminal_env({t.id: t for t in tasks}, cfg, images=images,
                                  rollout_log=output_dir / "rollouts.jsonl", agent=agent,
                                  on_result=(lambda task, record: curriculum.record(task.id, record.verifier))
                                  if curriculum else None)
    rows = [{"prompt": agent.build_messages(t), "task_id": t.id} for t in tasks]
    # A step needs `prompts_per_step` distinct prompts; repeat a small task set to fill it.
    plan = batch_plan(cfg.train.prompts_per_step, cfg.train.num_generations, cfg.train.micro_batch_size,
                      world_size())
    rows = rows * max(1, math.ceil(plan["prompts_per_step"] / len(rows)))
    dataset = Dataset.from_list(rows)

    values = build_grpo_args(cfg, output_dir)
    values["max_tool_calling_iterations"] = agent.max_turns
    log(f"[forge] each step: {plan['prompts_per_step']} tasks x {cfg.train.num_generations} rollouts = "
        f"{plan['completions_per_step']} episodes on {plan['world_size']} process(es); micro-batch "
        f"{plan['per_device_train_batch_size']}, gradient accumulation {plan['gradient_accumulation_steps']}")
    (output_dir / "batch_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    if not _bf16_supported():
        values["bf16"] = False
    kept, dropped = _filter_fields(GRPOConfig, values)
    if dropped:
        log(f"[forge] this TRL version ignores: {', '.join(dropped)}")
    args = GRPOConfig(**kept)

    lora = cfg.train.lora
    peft_config = LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                             target_modules=lora.target_modules, task_type="CAUSAL_LM") if lora.enabled else None
    trainer_class: type = GRPOTrainer
    store = None
    if cfg.replay.enabled and cfg.replay.capture_grpo:
        from ..replay.capture import capturing_trainer_class
        from ..replay.store import TrajectoryStore
        store = TrajectoryStore(cfg.trajectory_store_dir)
        trainer_class = capturing_trainer_class(GRPOTrainer, store, run_name or output_dir.parent.name,
                                                cfg.replay.store_prompt_ids, log=log)
    callbacks = [_diagnostics_callback(output_dir / "diagnostics.jsonl")]
    if curriculum is not None:
        from .curriculum import curriculum_callback, curriculum_trainer_class
        trainer_class = curriculum_trainer_class(trainer_class, curriculum, [str(row["task_id"]) for row in rows])
        callbacks.append(curriculum_callback(curriculum))
        log(f"[forge] curriculum: learnability sampling over {len(tasks)} tasks")
    elif base is not None:
        from .curriculum import curriculum_trainer_class
        from .sampling import StaticWeights
        trainer_class = curriculum_trainer_class(trainer_class, StaticWeights(base),
                                                 [str(row["task_id"]) for row in rows])
    trainer = trainer_class(model=model_path, args=args, train_dataset=dataset,
                          environment_factory=env_class, peft_config=peft_config, callbacks=callbacks)
    resume = latest_checkpoint(output_dir)
    if resume:
        log(f"[forge] resuming from {resume}")
    try:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    finally:
        if store is not None:
            store.close()

    final = output_dir / "final"
    trainer.save_model(str(final))
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    return final
