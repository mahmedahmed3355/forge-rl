"""Load the model/agent and generate attempts.

Two backends:
  - "vllm": fast rollout generation (recommended for RL)
  - "hf":   plain transformers (simple fallback, slower)

The rest of the repo only calls `Agent.generate(...)`, so the backend is swappable.
"""
from typing import List


class Agent:
    def __init__(self, config: dict):
        self.cfg = config["model"]
        # TODO (you): load the model.
        #   backend == "vllm" -> from vllm import LLM; self.llm = LLM(name)
        #   backend == "hf"   -> AutoModelForCausalLM + AutoTokenizer (+ LoRA at train time)
        raise NotImplementedError

    def generate(self, prompt: str, n: int | None = None) -> List[str]:
        """Return `n` sampled completions for one prompt (the rollouts)."""
        # TODO (you): sample n completions with temperature / max_new_tokens from cfg
        raise NotImplementedError
