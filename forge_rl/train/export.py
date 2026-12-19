"""Export the trained agent as a standalone model (LoRA merged into the weights)."""
from __future__ import annotations

from pathlib import Path

from .sft import merge_adapter


def export_model(base_model: str, adapter: Path, output: Path, push_to_hub: str | None = None,
                 private: bool = True) -> Path:
    if (adapter / "adapter_config.json").is_file():
        merged = merge_adapter(base_model, adapter, output)
    else:   # full fine-tuning: the checkpoint already is the model
        import shutil  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415
        shutil.copytree(adapter, output, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*", "trainer_state.json"))
        if not (output / "tokenizer_config.json").is_file():
            AutoTokenizer.from_pretrained(base_model).save_pretrained(str(output))
        merged = output
    (merged / "FORGE_RL.md").write_text(
        f"# Trained with forge-rl\n\n- base model: `{base_model}`\n- adapter: `{adapter}`\n\n"
        "Serve it with tool calling enabled, e.g.\n\n"
        f"```bash\nvllm serve {output} --enable-auto-tool-choice --tool-call-parser hermes\n```\n",
        encoding="utf-8")
    if push_to_hub:
        from huggingface_hub import HfApi  # noqa: PLC0415
        api = HfApi()
        api.create_repo(push_to_hub, private=private, exist_ok=True)
        api.upload_folder(folder_path=str(merged), repo_id=push_to_hub)
    return merged
