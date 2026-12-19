"""Serve a trained agent: the vLLM command with the right tool-call parser, plus the agent's spec.

The model was trained inside a scaffold (system prompt, tools, turn budget). Serving the weights alone
loses half of it, so `forge serve` also writes `agent.json` with the exact prompt and tool schemas the
model was trained with; any OpenAI-compatible client can use them.
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

# forge-rl tool-call format -> vLLM --tool-call-parser
VLLM_PARSERS = {"hermes": "hermes", "qwen3_coder": "qwen3_xml", "mistral": "mistral", "json": "llama3_json"}


def detect_tool_format(model: str, configured: str, tools: list[dict[str, Any]],
                       chat_template_kwargs: dict[str, Any] | None = None) -> tuple[str, str]:
    """(format, how it was decided). Uses model.tool_parser unless it is auto; then renders a tool call
    with the model's own chat template and recognises the format."""
    if configured != "auto":
        return configured, "model.tool_parser"
    try:
        from transformers import AutoTokenizer

        from .modelcheck import _probe_call, detect_format
        tokenizer: Any = AutoTokenizer.from_pretrained(model)
        conversation = [{"role": "user", "content": "List /app."}]
        call = _probe_call(tools)
        kwargs = chat_template_kwargs or {}
        prefix = tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True, tokenize=False,
                                               **kwargs)
        full = tokenizer.apply_chat_template([*conversation, {"role": "assistant", "content": "", "tool_calls": [call]}],
                                             tools=tools, tokenize=False, **kwargs)
        prefix, full = str(prefix), str(full)
        fmt = detect_format(full[len(prefix):] if full.startswith(prefix) else full)
        if fmt:
            return fmt, "detected from the chat template"
    except Exception as exc:  # no transformers, no network, unusual template
        return "hermes", f"could not detect ({str(exc)[:80]}); assuming hermes, set model.tool_parser to override"
    return "hermes", "could not detect; assuming hermes, set model.tool_parser to override"


def vllm_command(model: str, *, adapter: str | None = None, tool_format: str = "hermes", host: str = "0.0.0.0",
                 port: int = 8000, served_name: str = "forge-agent", max_model_len: int | None = None,
                 chat_template_kwargs: dict[str, Any] | None = None, lora_rank: int = 64,
                 extra: list[str] | None = None) -> list[str]:
    command = ["vllm", "serve", model, "--host", host, "--port", str(port),
               "--enable-auto-tool-choice", "--tool-call-parser", VLLM_PARSERS.get(tool_format, "hermes")]
    if adapter:
        # The adapter is served under `served_name`; the bare base model stays reachable under its own name.
        command += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--lora-modules", f"{served_name}={adapter}"]
    else:
        command += ["--served-model-name", served_name]
    if max_model_len:
        command += ["--max-model-len", str(max_model_len)]
    if chat_template_kwargs:
        command += ["--default-chat-template-kwargs", json.dumps(chat_template_kwargs)]
    return command + list(extra or [])


def agent_spec(agent: Any, *, base_url: str, served_name: str, chat_template_kwargs: dict[str, Any] | None,
               tool_format: str) -> dict[str, Any]:
    try:
        system_prompt: str | None = agent.system_prompt(None)
        note = None
    except Exception:
        system_prompt, note = None, "this agent builds its system prompt from the task; use the Agent class"
    spec: dict[str, Any] = {
        "base_url": base_url, "model": served_name, "agent": agent.describe()["agent"],
        "system_prompt": system_prompt, "tools": agent.tool_schemas(), "max_turns": agent.max_turns,
        "tool_format": tool_format, "chat_template_kwargs": chat_template_kwargs or {},
        "notes": [n for n in (note, "Send the task instruction as the first user message, run each tool call in "
                                    "the task's environment and return the output as a `tool` message, exactly as "
                                    "during training.") if n],
    }
    return spec


def pick_lora_rank(adapter: str | None, default: int = 64) -> int:
    if not adapter:
        return default
    try:
        rank = int(json.loads((Path(adapter) / "adapter_config.json").read_text(encoding="utf-8")).get("r", default))
    except (OSError, ValueError):
        return default
    return next((r for r in (8, 16, 32, 64, 128, 256, 320, 512) if r >= rank), 512)


def format_command(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)
