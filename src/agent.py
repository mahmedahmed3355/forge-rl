"""Model adapters used by the rollout engine."""
from __future__ import annotations

from typing import Sequence


class Agent:
    """Thin generation adapter with interchangeable HF and vLLM backends."""

    def __init__(self, config: dict):
        self.cfg = config["model"]
        self.backend = self.cfg.get("backend", "hf").lower()
        self.model_name = self.cfg["name"]
        self.max_new_tokens = int(self.cfg.get("max_new_tokens", 1024))
        self.temperature = float(self.cfg.get("temperature", 0.8))
        if self.max_new_tokens <= 0:
            raise ValueError("model.max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("model.temperature cannot be negative")
        if self.backend == "hf":
            self._load_hf()
        elif self.backend == "vllm":
            self._load_vllm()
        else:
            raise ValueError(f"Unsupported model backend: {self.backend!r}")

    def _load_hf(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install torch and transformers to use backend='hf'") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=False,
        )
        adapter_path = self.cfg.get("adapter_path")
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Install peft to load a trained adapter") from exc
            self.model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            self.model = base_model
        self.model.eval()

    def _load_vllm(self) -> None:
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("Install vllm to use backend='vllm'") from exc
        self.llm = LLM(model=self.model_name, trust_remote_code=False)

    def generate(self, prompt: str, n: int | None = None) -> list[str]:
        count = int(n or 1)
        if count < 1:
            raise ValueError("n must be at least 1")
        if self.backend == "vllm":
            from vllm import SamplingParams
            params = SamplingParams(
                n=count, temperature=self.temperature,
                max_tokens=self.max_new_tokens,
            )
            result = self.llm.generate([prompt], params, use_tqdm=False)
            return [item.text for item in result[0].outputs]

        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        do_sample = self.temperature > 0
        with torch.inference_mode():
            sequences = self.model.generate(
                **inputs, do_sample=do_sample,
                temperature=max(self.temperature, 1e-5) if do_sample else None,
                num_return_sequences=count, max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)
