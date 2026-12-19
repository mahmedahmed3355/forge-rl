"""RLVR fine-tuning with TRL's GRPOTrainer.

This first implementation targets single-turn artifact tasks. Agentic shell
interaction is deliberately kept out of the training loop until a sandboxed
environment runner is configured.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from .reward import compute_reward
from .task_loader import Task, load_tasks


def _completion_text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # TRL chat completions are commonly represented as [{role, content}].
        return "\n".join(str(item.get("content", "")) if isinstance(item, dict) else str(item)
                         for item in value)
    if isinstance(value, dict):
        return str(value.get("content", ""))
    return str(value)


def train(config_path: str = "config/default.yaml") -> Path:
    with Path(config_path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    tasks = load_tasks(cfg["paths"]["train_tasks"], expected_split="train")
    if not tasks:
        raise ValueError("No training tasks found")

    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError("Install the dependencies in requirements.txt to run GRPO") from exc

    # Map task ids to immutable task definitions. Each generated completion is
    # written to that task's configured answer path and judged by its verifier.
    task_by_id: dict[str, Task] = {task.id: task for task in tasks}
    rows = [{
        "prompt": (
            f"You are solving an engineering task. Return only the requested artifact.\n\n"
            f"Task ID: {task.id}\nDomain: {task.domain}\nDifficulty: {task.difficulty}\n\n"
            f"{task.instruction}"
        ),
        "task_id": task.id,
    } for task in tasks]
    dataset = Dataset.from_list(rows)

    def verifier_reward(completions, task_id, **kwargs):
        ids = task_id if isinstance(task_id, (list, tuple)) else [task_id] * len(completions)
        rewards = []
        for completion, identifier in zip(completions, ids):
            task = task_by_id[str(identifier)]
            result = compute_reward(task, _completion_text(completion))
            rewards.append(float(result.reward))
        return rewards

    model_cfg = cfg["model"]
    if model_cfg.get("backend", "hf") != "hf":
        raise ValueError("GRPO training currently requires model.backend='hf'; vLLM serving is a later scaling option")
    lora_cfg = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        task_type="CAUSAL_LM",
    )
    train_cfg = cfg.get("train", {})
    grpo_args = GRPOConfig(
        output_dir=str(Path(cfg["paths"].get("output_dir", "outputs")) / "grpo"),
        learning_rate=float(train_cfg.get("learning_rate", 1e-6)),
        per_device_train_batch_size=int(train_cfg.get("batch_size", 1)),
        num_train_epochs=float(train_cfg.get("epochs", 1)),
        max_steps=int(train_cfg.get("max_steps", 200)),
        num_generations=int(model_cfg.get("num_samples", 4)),
        max_completion_length=int(model_cfg.get("max_new_tokens", 1024)),
        temperature=float(model_cfg.get("temperature", 0.8)),
        logging_steps=1,
        save_steps=25,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=model_cfg["name"],
        reward_funcs=verifier_reward,
        args=grpo_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    output = Path(cfg["paths"].get("output_dir", "outputs")) / "grpo" / "final"
    output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output))
    print(f"Saved trained model/adapter to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
