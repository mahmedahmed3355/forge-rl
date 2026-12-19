"""`forge check-model`: will this model work with forge-rl, before any GPU time is spent?

Only the tokenizer (and the model config, for the context length) is downloaded, so it runs on a
laptop in seconds. Checks:

* the chat template exists and renders the agent's tools (otherwise the model never sees them);
* TRL knows how to parse its tool calls (GRPO training refuses to start otherwise);
* a tool call written in the model's own format survives a round trip through the parsers that
  evaluation and training use, and which text format it is (to pick `model.tool_parser`);
* multi-turn tool conversations keep their prefix (otherwise TRL swaps in a training template);
* assistant-only loss is available for SFT warm-up;
* the context window is at least `model.max_model_len`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent.parsing import parse_assistant_text, parse_with_tokenizer

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    status: str
    name: str
    detail: str


def _probe_call(tools: list[dict[str, Any]]) -> dict[str, Any]:
    schema = tools[0]["function"]
    params = schema.get("parameters", {}).get("properties", {})
    name = schema["name"]
    first = next(iter(params), None)
    args = {first: "ls -la /app"} if first else {}
    return {"type": "function", "function": {"name": name, "arguments": args}}


def detect_format(text: str) -> str | None:
    for parser in ("qwen3_coder", "hermes", "mistral", "json"):
        if parse_assistant_text(text, parser).get("tool_calls"):
            return parser
    return None


def check_tokenizer(tokenizer: Any, tools: list[dict[str, Any]], chat_template_kwargs: dict[str, Any] | None = None,
                    tool_parser: str = "auto") -> list[Check]:
    kwargs = chat_template_kwargs or {}
    checks: list[Check] = []
    if not getattr(tokenizer, "chat_template", None):
        return [Check(FAIL, "chat template", "the tokenizer has no chat template; use an instruct/chat model")]
    checks.append(Check(OK, "chat template", "present"))

    conversation = [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "List /app."}]
    try:
        rendered = tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True,
                                                 tokenize=False, **kwargs)
    except Exception as exc:
        try:                                   # some templates (older Mistral) reject a system message
            conversation = conversation[1:]
            rendered = tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True,
                                                     tokenize=False, **kwargs)
        except Exception:
            return [*checks, Check(FAIL, "tools in prompt", f"the template fails with tools: {exc}")]
        checks.append(Check(FAIL, "system message",
                            f"the template rejects a system message ({str(exc)[:100]}). Use an agent whose "
                            "build_messages() puts the instructions in the user message (see docs/agents.md)."))
    missing = [t["function"]["name"] for t in tools if t["function"]["name"] not in rendered]
    if missing:
        checks.append(Check(FAIL, "tools in prompt", f"the template ignores tools; not rendered: {', '.join(missing)}"))
    else:
        checks.append(Check(OK, "tools in prompt", f"{len(tools)} tool(s) rendered"))

    trl_ok = False
    try:
        from trl.chat_template_utils import add_response_schema
        if getattr(tokenizer, "response_schema", None) is None and getattr(tokenizer, "response_template", None) is None:
            add_response_schema(tokenizer)
        trl_ok = True
        checks.append(Check(OK, "TRL tool-call parsing", "known chat template: GRPO can read the model's tool calls"))
    except ImportError:
        checks.append(Check(WARN, "TRL tool-call parsing", "TRL not installed (pip install 'terminal-forge-rl[train]')"))
    except Exception as exc:
        checks.append(Check(FAIL, "TRL tool-call parsing",
                            f"TRL does not know this chat template, GRPO training will not start ({str(exc)[:160]}). "
                            "Evaluation and SFT still work with model.tool_parser."))

    # Round trip: render a tool call the way the model would write it, then parse it back.
    call = _probe_call(tools)
    try:
        prefix = tokenizer.apply_chat_template(conversation, tools=tools, add_generation_prompt=True,
                                               tokenize=True, return_dict=True, **kwargs)["input_ids"]
        full = tokenizer.apply_chat_template([*conversation, {"role": "assistant", "content": "", "tool_calls": [call]}],
                                             tools=tools, tokenize=True, return_dict=True, **kwargs)["input_ids"]
    except Exception as exc:
        checks.append(Check(FAIL, "tool-call round trip", f"the template cannot render a tool call: {exc}"))
        return checks
    prefix, full = list(prefix), list(full)
    if full[:len(prefix)] != prefix:
        checks.append(Check(WARN, "tool-call round trip", "the rendered call does not extend the generation prompt; "
                                                         "cannot check parsing"))
    else:
        from .agent.policies import decode_for_parsing
        completion = full[len(prefix):]
        text = decode_for_parsing(tokenizer, completion)
        fmt = detect_format(text)
        expected = call["function"]
        if trl_ok:
            parsed = parse_with_tokenizer(tokenizer, completion, prefix, tools)
            got = (parsed or {}).get("tool_calls") or []
            if got and got[0]["function"] == expected:
                checks.append(Check(OK, "round trip (TRL parser)", "tool call recovered exactly"))
            else:
                checks.append(Check(FAIL, "round trip (TRL parser)", f"expected {expected}, got {got or 'nothing'}"))
        parser = tool_parser if tool_parser != "auto" else "auto"
        got = parse_assistant_text(text, parser).get("tool_calls") or []
        if got and got[0]["function"] == expected:
            checks.append(Check(OK, "round trip (text parser)",
                                f"format: {fmt}" + ("" if tool_parser != "auto" else f" (model.tool_parser: auto or {fmt})")))
        else:
            hint = f"; set model.tool_parser: {fmt}" if fmt and fmt != tool_parser else ""
            checks.append(Check(WARN if trl_ok else FAIL, "round trip (text parser)",
                                f"model.tool_parser={tool_parser} cannot read this format{hint}. Rendered: {text[:160]!r}"))

    try:
        from trl.chat_template_utils import (
            get_training_chat_template,
            is_chat_template_prefix_preserving,
        )
        if is_chat_template_prefix_preserving(tokenizer):
            checks.append(Check(OK, "multi-turn prefix", "tool turns append to the conversation (no re-rendering)"))
        elif get_training_chat_template(tokenizer) is not None:
            checks.append(Check(OK, "multi-turn prefix", "not prefix-preserving; TRL ships a training template for it"))
        else:
            checks.append(Check(FAIL, "multi-turn prefix",
                                "not prefix-preserving and TRL has no training template: multi-turn GRPO will fail"))
        has_markers = "generation" in str(get_training_chat_template(tokenizer) or tokenizer.chat_template)
        checks.append(Check(OK if has_markers else WARN, "SFT assistant-only loss",
                            "available" if has_markers else "not available; SFT warm-up trains on the whole conversation"))
    except ImportError:
        pass
    except Exception as exc:
        checks.append(Check(WARN, "multi-turn prefix", f"could not check: {str(exc)[:160]}"))
    return checks


def check_model(model: str, tools: list[dict[str, Any]], *, chat_template_kwargs: dict[str, Any] | None = None,
                tool_parser: str = "auto", max_model_len: int | None = None) -> list[Check]:
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError:
        return [Check(FAIL, "transformers", "pip install 'terminal-forge-rl[train]' to check models")]
    try:
        tokenizer = AutoTokenizer.from_pretrained(model)
    except Exception as exc:
        return [Check(FAIL, "tokenizer", f"cannot load the tokenizer of {model!r}: {str(exc)[:300]}")]
    checks = [Check(OK, "tokenizer", type(tokenizer).__name__)]
    checks += check_tokenizer(tokenizer, tools, chat_template_kwargs, tool_parser)
    if max_model_len:
        try:
            config = AutoConfig.from_pretrained(model)
            text_config = getattr(config, "text_config", None) or config
            window = getattr(text_config, "max_position_embeddings", None)
            if window and window < max_model_len:
                checks.append(Check(WARN, "context window",
                                    f"model supports {window} tokens < model.max_model_len {max_model_len}"))
            elif window:
                checks.append(Check(OK, "context window", f"{window} tokens"))
        except Exception as exc:
            checks.append(Check(WARN, "context window", f"could not read the model config: {str(exc)[:160]}"))
    return checks
