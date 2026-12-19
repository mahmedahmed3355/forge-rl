"""Policies: anything that maps conversations to the next assistant message.

* `VLLMPolicy`  – local model with offline vLLM (fast, batched, LoRA hot-swap).
* `HFPolicy`    – local model with plain transformers (simple fallback).
* `OpenAIPolicy`– any OpenAI-compatible endpoint (a teacher model, `vllm serve`, ...).

All of them return messages in the same TRL-style format:
{"role": "assistant", "content": str, "tool_calls": [{"type": "function",
 "function": {"name": str, "arguments": dict}}]}
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from .parsing import parse_assistant_text, parse_with_tokenizer


@dataclass
class PolicyReply:
    message: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None          # "context_exceeded" or an error message


class Policy(Protocol):
    name: str

    def generate(self, conversations: list[list[dict[str, Any]]], tools: list[dict[str, Any]]) -> list[PolicyReply]:
        ...

    def close(self) -> None:
        ...


# Special tokens that carry tool-call structure and must survive decoding for the text parsers.
_STRUCTURAL = {"[TOOL_CALLS]", "[ARGS]", "<tool_call>", "</tool_call>"}


def decode_for_parsing(tokenizer: Any, ids: list[int]) -> str:
    """Decode a completion, dropping special tokens (end of turn, padding) but keeping tool-call markers."""
    text = str(tokenizer.decode(ids, skip_special_tokens=False))
    for token in sorted(set(getattr(tokenizer, "all_special_tokens", []) or []), key=len, reverse=True):
        if token and token not in _STRUCTURAL:
            text = text.replace(token, "")
    return text


def _merge_parse(tokenizer: Any, ids: list[int], prefix: list[int], tools: list[Any], text: str,
                 parser: str = "auto") -> dict[str, Any]:
    parsed = parse_with_tokenizer(tokenizer, ids, prefix, tools)
    if parsed is None or not parsed.get("tool_calls"):
        fallback = parse_assistant_text(text, parser)
        if fallback.get("tool_calls") or parsed is None:
            return fallback
    return parsed


# ------------------------------------------------------------------ OpenAI
def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add tool_call ids and JSON-string arguments that OpenAI-style APIs require."""
    converted: list[dict[str, Any]] = []
    pending: list[str] = []
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "assistant":
            out: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
            calls = message.get("tool_calls") or []
            if calls:
                out["tool_calls"] = []
                pending = []
                for j, call in enumerate(calls):
                    call_id = call.get("id") or f"call_{index}_{j}"
                    pending.append(call_id)
                    fn = call["function"]
                    args = fn.get("arguments", {})
                    out["tool_calls"].append({"id": call_id, "type": "function", "function": {
                        "name": fn["name"], "arguments": args if isinstance(args, str) else json.dumps(args)}})
            converted.append(out)
        elif role == "tool":
            call_id = pending.pop(0) if pending else f"call_{index}"
            converted.append({"role": "tool", "tool_call_id": call_id, "content": str(message.get("content", ""))})
        else:
            converted.append({"role": role, "content": message.get("content", "")})
    return converted


class OpenAIPolicy:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, temperature: float = 0.7,
                 max_tokens: int = 2048, concurrency: int = 8, timeout: float = 600, retries: int = 5,
                 tool_parser: str = "auto"):
        self.base_url = base_url.rstrip("/")
        self.tool_parser = tool_parser
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.concurrency = concurrency
        self.timeout = timeout
        self.retries = retries
        self.name = f"openai:{model}"

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        delay = 2.0
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:500]
                retryable = exc.code in (408, 409, 429) or exc.code >= 500
                if exc.code == 400 and ("context" in detail.lower() or "maximum" in detail.lower()):
                    raise ContextExceeded(detail) from exc
                if not retryable or attempt == self.retries:
                    raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise RuntimeError(f"request failed: {exc}") from exc
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def _one(self, conversation: list[dict[str, Any]], tools: list[dict[str, Any]]) -> PolicyReply:
        payload = {"model": self.model, "messages": to_openai_messages(conversation), "tools": tools,
                   "temperature": self.temperature, "max_tokens": self.max_tokens}
        try:
            data = self._post(payload)
        except ContextExceeded:
            return PolicyReply({"role": "assistant", "content": ""}, error="context_exceeded")
        except RuntimeError as exc:
            return PolicyReply({"role": "assistant", "content": ""}, error=str(exc))
        choice = (data.get("choices") or [{}])[0].get("message") or {}
        message: dict[str, Any] = {"role": "assistant", "content": choice.get("content") or ""}
        calls = []
        for call in choice.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {"command": args} if fn.get("name") == "run_command" else {}
            calls.append({"type": "function", "function": {"name": fn.get("name", ""), "arguments": args}})
        if not calls and message["content"]:
            parsed = parse_assistant_text(message["content"], self.tool_parser)
            calls = parsed.get("tool_calls") or []
            message["content"] = parsed["content"] if calls else message["content"]
        if calls:
            message["tool_calls"] = calls
        usage = data.get("usage") or {}
        return PolicyReply(message, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    def generate(self, conversations, tools):
        with ThreadPoolExecutor(max_workers=max(1, self.concurrency)) as pool:
            return list(pool.map(lambda c: self._one(c, tools), conversations))

    def close(self) -> None:
        pass


class ContextExceeded(RuntimeError):
    pass


# --------------------------------------------------------------------- HF
def _torch_dtype(name: str):
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return getattr(torch, name)


class HFPolicy:
    def __init__(self, model_path: str, adapter_path: str | None = None, *, temperature: float = 0.7,
                 max_tokens: int = 2048, max_model_len: int = 32768, dtype: str = "auto",
                 chat_template_kwargs: dict[str, Any] | None = None, tool_parser: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        model: Any = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=_torch_dtype(dtype), device_map="auto" if torch.cuda.is_available() else None)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_model_len = max_model_len
        self.kwargs = chat_template_kwargs or {}
        self.tool_parser = tool_parser
        self.name = f"hf:{model_path}" + (f"+{adapter_path}" if adapter_path else "")

    def _one(self, conversation, tools) -> PolicyReply:
        encoded: Any = self.tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True,
                                                          tokenize=True, return_dict=True, **self.kwargs)
        prefix: list[int] = list(encoded["input_ids"])
        if len(prefix) + 16 > self.max_model_len:
            return PolicyReply({"role": "assistant", "content": ""}, len(prefix), error="context_exceeded")
        budget = min(self.max_tokens, self.max_model_len - len(prefix))
        device = next(self.model.parameters()).device
        input_ids = self.torch.tensor([prefix], device=device)
        sample = self.temperature > 0
        with self.torch.inference_mode():
            out = self.model.generate(input_ids=input_ids, attention_mask=self.torch.ones_like(input_ids),
                                      max_new_tokens=budget, do_sample=sample,
                                      temperature=self.temperature if sample else None,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        ids = out[0, len(prefix):].tolist()
        text = decode_for_parsing(self.tokenizer, ids)
        return PolicyReply(_merge_parse(self.tokenizer, ids, prefix, tools, text, self.tool_parser),
                           len(prefix), len(ids))

    def generate(self, conversations, tools):
        return [self._one(c, tools) for c in conversations]

    def close(self) -> None:
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


# ------------------------------------------------------------------- vLLM
class VLLMPolicy:
    def __init__(self, model_path: str, *, temperature: float = 0.7, max_tokens: int = 2048,
                 max_model_len: int = 32768, dtype: str = "auto", gpu_memory_utilization: float = 0.85,
                 chat_template_kwargs: dict[str, Any] | None = None, enable_lora: bool = False,
                 max_lora_rank: int = 64, tool_parser: str = "auto"):
        from transformers import AutoTokenizer
        from vllm import LLM
        if dtype == "auto" and not _bf16_capable():
            dtype = "half"            # e.g. Kaggle / Colab T4 (compute capability 7.5) has no bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        kwargs: dict[str, Any] = dict(model=model_path, max_model_len=max_model_len,
                                      gpu_memory_utilization=gpu_memory_utilization, dtype=dtype)
        if enable_lora:
            kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank)
        self.llm = LLM(**kwargs)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_model_len = max_model_len
        self.kwargs = chat_template_kwargs or {}
        self.tool_parser = tool_parser
        self.lora_request = None
        self._lora_counter = 0
        self.model_path = model_path
        self.name = f"vllm:{model_path}"

    def set_adapter(self, adapter_path: str | None) -> None:
        if adapter_path is None:
            self.lora_request = None
            self.name = f"vllm:{self.model_path}"
            return
        from vllm.lora.request import LoRARequest
        self._lora_counter += 1
        self.lora_request = LoRARequest(f"adapter{self._lora_counter}", self._lora_counter, adapter_path)
        self.name = f"vllm:{self.model_path}+{adapter_path}"

    def generate(self, conversations, tools):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        replies: list[PolicyReply | None] = [None] * len(conversations)
        prompts, params, index = [], [], []
        for i, conversation in enumerate(conversations):
            encoded: Any = self.tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True,
                                                              tokenize=True, return_dict=True, **self.kwargs)
            prefix: list[int] = list(encoded["input_ids"])
            if len(prefix) + 16 > self.max_model_len:
                replies[i] = PolicyReply({"role": "assistant", "content": ""}, len(prefix), error="context_exceeded")
                continue
            prompts.append(TokensPrompt(prompt_token_ids=list(prefix)))
            params.append(SamplingParams(temperature=self.temperature,
                                         max_tokens=min(self.max_tokens, self.max_model_len - len(prefix))))
            index.append((i, list(prefix)))
        if prompts:
            outputs = self.llm.generate(prompts, params, lora_request=self.lora_request, use_tqdm=False)
            for (i, prefix), output in zip(index, outputs, strict=False):
                completion = output.outputs[0]
                ids = list(completion.token_ids)
                text = decode_for_parsing(self.tokenizer, ids)
                replies[i] = PolicyReply(_merge_parse(self.tokenizer, ids, prefix, tools, text, self.tool_parser),
                                         len(prefix), len(ids))
        return replies  # type: ignore[return-value]

    def close(self) -> None:
        try:
            import gc

            import torch
            del self.llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _bf16_capable() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        return False


# ---------------------------------------------------------------- factory
def vllm_available() -> bool:
    try:
        import torch
        import vllm  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def make_local_policy(cfg, model_path: str, adapter_path: str | None = None, *, backend: str = "auto",
                      temperature: float | None = None, lora_capable: bool = False) -> Any:
    """Local policy for evaluation / calibration / self-collected warm-up data."""
    temp = cfg.eval.temperature if temperature is None else temperature
    choice = backend if backend != "auto" else ("vllm" if vllm_available() else "hf")
    common = dict(temperature=temp, max_tokens=cfg.agent.max_tokens_per_turn,
                  max_model_len=cfg.model.max_model_len, dtype=cfg.model.dtype,
                  chat_template_kwargs=cfg.chat_template_kwargs(), tool_parser=cfg.model.tool_parser)
    if choice == "vllm":
        rank = next((r for r in (8, 16, 32, 64, 128, 256, 320, 512) if r >= cfg.train.lora.r), 512)
        policy = VLLMPolicy(model_path, enable_lora=lora_capable or adapter_path is not None,
                            max_lora_rank=max(64, rank), **common)
        policy.set_adapter(adapter_path)
        return policy
    if choice == "hf":
        return HFPolicy(model_path, adapter_path, **common)
    raise ValueError(f"unsupported local backend {choice!r}")


def make_teacher_policy(cfg) -> OpenAIPolicy | None:
    teacher = cfg.warmup.teacher
    if not teacher.base_url or not teacher.model:
        return None
    return OpenAIPolicy(teacher.base_url, teacher.model, api_key=os.environ.get(teacher.api_key_env),
                        temperature=cfg.agent.temperature, max_tokens=cfg.agent.max_tokens_per_turn,
                        concurrency=cfg.sandbox.max_concurrency, tool_parser=teacher.tool_parser)


def make_endpoint_policy(cfg, base_url: str, model: str, api_key_env: str = "OPENAI_API_KEY") -> OpenAIPolicy:
    return OpenAIPolicy(base_url, model, api_key=os.environ.get(api_key_env), temperature=cfg.eval.temperature,
                        max_tokens=cfg.agent.max_tokens_per_turn, concurrency=cfg.sandbox.max_concurrency,
                        tool_parser=cfg.model.tool_parser)
