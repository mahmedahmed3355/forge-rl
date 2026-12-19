"""Optional supervised warm-up using trusted task oracle solutions."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml


def run_sft(config: dict) -> Path:
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError("Install the dependencies in requirements.txt to run SFT") from exc

    from .task_loader import load_tasks
    tasks = load_tasks(config["paths"]["train_tasks"], expected_split="train")
    examples = []
    for task in tasks:
        if not task.oracle_cmd:
            continue
        proc = subprocess.run(task.oracle_cmd, cwd=task.path, shell=True,
                              executable="/bin/bash", text=True, capture_output=True,
                              timeout=task.timeout_seconds, check=False)
        if proc.returncode != 0 or not task.answer_path.is_file():
            raise RuntimeError(f"Oracle failed for {task.id}: {proc.stderr}")
        solution = task.answer_path.read_text(encoding="utf-8")
        examples.append({"text": f"### Instruction\n{task.instruction}\n\n### Answer\n{solution}"})
    if not examples:
        raise ValueError("No usable oracle solutions found in training tasks")

    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=False)
    lora = config.get("lora", {})
    peft_config = LoraConfig(
        r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        task_type="CAUSAL_LM",
    )
    output = Path(config["paths"].get("output_dir", "outputs")) / "sft"
    args = SFTConfig(output_dir=str(output), num_train_epochs=1,
                     per_device_train_batch_size=1, report_to="none")
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(examples),
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train()
    trainer.save_model(str(output))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config/default.yaml")
    args = parser.parse_args()
    with Path(args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    print(f"Saved SFT adapter to {run_sft(config)}")


if __name__ == "__main__":
    main()
