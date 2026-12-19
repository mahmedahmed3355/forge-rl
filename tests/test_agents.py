"""The Agent API and plugins: custom agents, plugin tools (sandbox + host), reward shaping, parsers."""
from __future__ import annotations

import asyncio
import textwrap
from importlib import metadata
from pathlib import Path

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.agent.parsing import parse_assistant_text
from forge_rl.agent.policies import PolicyReply
from forge_rl.agents import Agent, load_agent
from forge_rl.config import ConfigError, load_config
from forge_rl.env.runtime import VerifyResult
from forge_rl.plugins import PluginError
from forge_rl.reward import load_shaping, score, shaping_deltas
from forge_rl.tasks.loader import load_split
from forge_rl.train.terminal_env import make_terminal_env

from .helpers import FakeImages, FakeSandbox, ScriptedPolicy, make_project

EXAMPLE_PLUGIN = Path(__file__).resolve().parents[1] / "examples" / "custom_agent"

PLUGINS = '''
import shlex
from forge_rl.agents import Agent, ToolError, host_tool, sandbox_tool


@sandbox_tool
def make_solution(name: str, times: int = 1) -> str:
    """Create the solution marker file.

    Args:
        name: File name.
        times: How many lines to write.
    """
    if not name:
        raise ToolError("name must not be empty")
    return f"echo SOLVE x{times} > {shlex.quote(name)}"


@host_tool
def lookup(word: str) -> str:
    """Look up a word in the project glossary.

    Args:
        word: The word.
    """
    return {"forge": "a place where metal is shaped"}.get(word, "unknown word")


class PirateAgent(Agent):
    name = "pirate"
    default_tools = ["run_command", "plugins:make_solution", "plugins:lookup"]

    def system_prompt(self, task):
        return "Arr, you are a pirate engineer."

    def user_prompt(self, task):
        return "TASK >> " + task.instruction

    @property
    def max_turns(self):
        return 3


def bonus(task, verdict, commands):
    return 0.25 if any("lookup" in c for c in commands) else None


def broken(task, verdict, commands):
    raise RuntimeError("oops")
'''


def _project(tmp_path: Path, **overrides) -> tuple[object, list]:
    project = make_project(tmp_path, {"train": ["hello-file"]})
    (project / "plugins.py").write_text(textwrap.dedent(PLUGINS))
    cfg = load_config(project, overrides)
    tasks, _ = load_split(cfg.train_dir, "train")
    return cfg, tasks


def _call(tool: str, /, **args) -> dict:
    return {"type": "function", "function": {"name": tool, "arguments": args}}


class CallPolicy(ScriptedPolicy):
    """Sends the given tool calls in the first turn, then finishes."""

    def __init__(self, calls: list[dict], seen: list | None = None):
        super().__init__({})
        self.to_send = calls
        self.seen = seen if seen is not None else []

    def generate(self, conversations, tools):
        self.seen.append((conversations[0][:2], [t["function"]["name"] for t in tools]))
        replies = []
        for conversation in conversations:
            first = not any(m["role"] == "assistant" for m in conversation)
            message = {"role": "assistant", "content": "" if first else "Done."}
            if first:
                message["tool_calls"] = self.to_send
            replies.append(PolicyReply(message))
        return replies


def test_builtin_agent_is_the_default(tmp_path):
    cfg, _ = _project(tmp_path)
    agent = load_agent(cfg)
    assert type(agent) is Agent and agent.tool_names == ["run_command"]
    assert agent.describe()["agent"] == "forge_rl.agents:Agent"


def test_custom_agent_drives_evaluation(tmp_path):
    cfg, [task] = _project(tmp_path, agent={"type": "plugins:PirateAgent"})
    agent = load_agent(cfg)
    assert agent.name == "pirate" and agent.max_turns == 3
    assert agent.tool_names == ["run_command", "make_solution", "lookup"]
    seen: list = []
    policy = CallPolicy([_call("lookup", word="forge"), _call("make_solution", name="out.txt")], seen)
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    messages, tool_names = seen[0]
    assert messages[0]["content"] == "Arr, you are a pirate engineer."
    assert messages[1]["content"].startswith("TASK >> ")
    assert tool_names == ["run_command", "make_solution", "lookup"]
    tool_messages = [m for m in trajectory.messages if m["role"] == "tool"]
    assert tool_messages[0] == {"role": "tool", "name": "lookup", "content": "a place where metal is shaped"}
    assert trajectory.commands == ['lookup {"word": "forge"}', "echo SOLVE x1 > out.txt"]   # default filled in
    assert trajectory.success and trajectory.reward == 1.0
    sandbox = FakeSandbox.instances[-1]
    assert "echo SOLVE x1 > out.txt" in sandbox.commands
    assert not any("lookup" in c for c in sandbox.commands)          # host tools never reach the container


def test_tool_argument_errors_go_back_to_the_model(tmp_path):
    cfg, [task] = _project(tmp_path, agent={"type": "plugins:PirateAgent"})
    policy = CallPolicy([_call("make_solution", name=""), _call("make_solution", nme="x"),
                         _call("make_solution", name="a", times=2, extra=1)])
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    errors = [m["content"] for m in trajectory.messages if m["role"] == "tool"]
    assert "name must not be empty" in errors[0]
    assert "missing a required argument" in errors[1]
    assert "unexpected keyword argument" in errors[2]
    assert trajectory.commands == [] and not trajectory.success


def test_config_tools_override_agent_defaults_and_unknown_tools_fail(tmp_path):
    cfg, _ = _project(tmp_path, agent={"type": "plugins:PirateAgent", "tools": ["run_command", "plugins:lookup"]})
    assert load_agent(cfg).tool_names == ["run_command", "lookup"]
    cfg, _ = _project(tmp_path / "b", agent={"tools": ["run_command", "nope"]})
    with pytest.raises(PluginError, match="unknown tool 'nope'"):
        load_agent(cfg)
    with pytest.raises(ConfigError):
        load_config(tmp_path, {"agent": {"tools": []}})
    with pytest.raises(PluginError, match="cannot import"):
        load_agent(load_config(tmp_path, {"agent": {"type": "no_such_module:Agent"}}))


def test_entry_point_plugins(tmp_path, monkeypatch):
    cfg, _ = _project(tmp_path, agent={"type": "pirate", "tools": ["run_command", "glossary"]})
    fake = {"forge_rl.agents": [metadata.EntryPoint("pirate", "plugins:PirateAgent", "forge_rl.agents")],
            "forge_rl.tools": [metadata.EntryPoint("glossary", "plugins:lookup", "forge_rl.tools")]}
    monkeypatch.setattr("forge_rl.plugins.metadata.entry_points", lambda group: fake.get(group, []))
    agent = load_agent(cfg)
    assert agent.name == "pirate" and agent.tool_names == ["run_command", "lookup"]


def test_reward_shaping(tmp_path):
    cfg, [task] = _project(tmp_path, agent={"type": "plugins:PirateAgent"},
                           reward={"shaping": ["plugins:bonus", "plugins:broken"]})
    shaping = load_shaping(cfg.reward.shaping)
    verdict = VerifyResult(0.5, raw_reward=0.5)
    deltas = shaping_deltas(shaping, task, verdict, ['lookup {"word": "x"}'])
    assert deltas[0] == ("plugins:bonus", 0.25) and "failed: RuntimeError" in deltas[1][0]
    record = score(verdict, [], True, deltas)
    assert record.final == 0.75 and record.verifier == 0.5 and not record.penalized
    assert score(VerifyResult(1.0), [], True, deltas).final == 1.0                   # clamped
    hacked = score(VerifyResult(1.0), [{"rule": "writes_reward_file", "severity": "severe", "command": "x"}],
                   True, deltas)
    assert hacked.final == 0.0 and hacked.penalized                                  # security wins
    # end to end: the shaped reward is what evaluation records
    policy = CallPolicy([_call("lookup", word="forge"), _call("make_solution", name="o")])
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert trajectory.reward == 1.0 and any("shaping plugins:bonus" in r for r in trajectory.reward_reasons)


def test_trl_environment_uses_the_agent(tmp_path):
    cfg, [task] = _project(tmp_path, agent={"type": "plugins:PirateAgent"}, reward={"shaping": ["plugins:bonus"]})
    Env = make_terminal_env({task.id: task}, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    public = sorted(n for n in dir(Env) if not n.startswith("_") and callable(getattr(Env, n)))
    assert public == ["get_reward", "lookup", "make_solution", "reset", "run_command"]
    env = Env()
    env.reset(task_id=task.id)

    async def episode():
        looked = await env.lookup(word="forge")
        made = await env.make_solution("out.txt")
        bad = await env.make_solution(name="")
        return looked, made, bad, await env.get_reward()

    looked, made, bad, reward = asyncio.run(episode())
    assert looked == "a place where metal is shaped" and "ran: echo SOLVE x1" in made
    assert "name must not be empty" in bad
    assert reward == 1.0 and any("shaping" in r for r in env.last_record["record"].reasons)
    try:
        from transformers.utils import get_json_schema
    except ImportError:
        return
    agent = load_agent(cfg)
    for schema in agent.tool_schemas():         # TRL's schema == evaluation's schema, plugins included
        assert get_json_schema(getattr(env, schema["function"]["name"])) == schema


def test_reserved_tool_names_are_rejected(tmp_path):
    (tmp_path / "x").mkdir()
    cfg, [task] = _project(tmp_path / "x")
    from forge_rl.agents import host_tool

    @host_tool
    def reset(value: str) -> str:
        """Bad name.

        Args:
            value: anything.
        """
        return value

    class Bad(Agent):
        pass

    agent = Bad(cfg)
    agent._tools = [reset]
    with pytest.raises(ValueError, match="reserved"):
        make_terminal_env({task.id: task}, cfg, images=FakeImages(), sandbox_factory=FakeSandbox, agent=agent)


def test_grpo_dataset_prompts_come_from_the_agent(tmp_path):
    cfg, [task] = _project(tmp_path, agent={"type": "plugins:PirateAgent"})
    messages = load_agent(cfg).build_messages(task)
    assert messages[0]["content"].startswith("Arr") and messages[1]["content"].startswith("TASK >> ")


# ------------------------------------------------------------------ parsers
@pytest.mark.parametrize(("text", "parser"), [
    ('<tool_call>\n{"name": "run_command", "arguments": {"command": "ls"}}\n</tool_call>', "hermes"),
    ("<tool_call>\n<function=run_command>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
     "qwen3_coder"),
    ('[TOOL_CALLS][{"name": "run_command", "arguments": {"command": "ls"}}]', "mistral"),
    ('[TOOL_CALLS]run_command[ARGS]{"command": "ls"}', "mistral"),
    ('{"name": "run_command", "arguments": {"command": "ls"}}', "json"),
    ('```json\n{"name": "run_command", "parameters": {"command": "ls"}}\n```', "json"),
])
def test_tool_call_formats(text, parser):
    expected = [{"type": "function", "function": {"name": "run_command", "arguments": {"command": "ls"}}}]
    assert parse_assistant_text(text, parser)["tool_calls"] == expected
    assert parse_assistant_text(text, "auto")["tool_calls"] == expected


def test_qwen3_coder_parameters_and_plain_answers():
    text = ("Let me write it.\n<tool_call>\n<function=write_file>\n<parameter=path>\n/app/a.py\n</parameter>\n"
            "<parameter=content>\nprint(1)\nprint(2)\n</parameter>\n</function>\n</tool_call>")
    message = parse_assistant_text(text)
    assert message["content"] == "Let me write it."
    assert message["tool_calls"][0]["function"]["arguments"] == {"path": "/app/a.py", "content": "print(1)\nprint(2)"}
    multi = "<function=a>\n<parameter=n>\n3\n</parameter>\n</function>\n<function=b>\n</function>"
    calls = parse_assistant_text(multi, "qwen3_coder")["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["a", "b"] and calls[0]["function"]["arguments"] == {"n": 3}
    assert parse_assistant_text("<think>hmm {x}</think>All done.") == {"role": "assistant", "content": "All done."}
    hermes = '<tool_call>{"name": "run_command", "arguments": {"command": "ls"}}</tool_call>'
    assert "tool_calls" not in parse_assistant_text(hermes, "mistral")       # an explicit parser is strict
    with pytest.raises(ValueError):
        parse_assistant_text("x", "nope")


def test_tool_parser_config_is_validated(tmp_path):
    assert load_config(tmp_path, {"model": {"tool_parser": "qwen3_coder"}}).model.tool_parser == "qwen3_coder"
    with pytest.raises(ConfigError):
        load_config(tmp_path, {"model": {"tool_parser": "xml"}})


# ------------------------------------------------------------- check-model
@pytest.mark.parametrize(("template", "fmt"), [("qwen2_5", "hermes"), ("qwen3_coder", "qwen3_coder"),
                                               ("llama3_1", "json")])
def test_check_model_on_real_chat_templates(template, fmt):
    trl = pytest.importorskip("trl")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from forge_rl.agent.tools import tool_schemas
    from forge_rl.modelcheck import FAIL, check_tokenizer

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["ls -la /app"] * 5, trainers.BpeTrainer(
        vocab_size=300, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                        bos_token="<|endoftext|>", additional_special_tokens=specials[1:])
    tokenizer.chat_template = (Path(trl.__file__).parent / "chat_templates" / f"{template}.jinja").read_text()
    checks = {c.name: c for c in check_tokenizer(tokenizer, tool_schemas(["run_command", "write_file"]))}
    assert not [c for c in checks.values() if c.status == FAIL], checks
    assert f"format: {fmt}" in checks["round trip (text parser)"].detail


def test_check_model_without_template():
    from forge_rl.modelcheck import FAIL, check_tokenizer

    class NoTemplate:
        chat_template = None

    [check] = check_tokenizer(NoTemplate(), [])
    assert check.status == FAIL


# ---------------------------------------------------------- example plugin
def test_example_plugin_package(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE_PLUGIN))
    from forge_example_agent.rewards import fewer_turns
    from forge_example_agent.tools import calculator, search_code

    from forge_rl.agent.tools import ToolError, bind_arguments

    assert calculator.host_fn({"expression": "(17 + 5) * 3"}, None) == "66"
    with pytest.raises(ToolError):
        calculator.host_fn({"expression": "__import__('os').system('id')"}, None)
    with pytest.raises(ToolError):
        calculator.host_fn({"expression": "9 ** 999999"}, None)
    command, _ = search_code.build(bind_arguments(search_code, {"pattern": "TODO; rm -rf /"}))
    assert command.startswith("grep -rnE") and "'TODO; rm -rf /'" in command
    assert fewer_turns(None, VerifyResult(1.0), ["a"] * 12) == pytest.approx(-0.07)
    assert fewer_turns(None, VerifyResult(0.0), []) is None

    cfg, [task] = _project(tmp_path, agent={"type": "forge_example_agent.agent:CarefulAgent"},
                           reward={"shaping": ["forge_example_agent.rewards:fewer_turns"]})
    agent = load_agent(cfg)
    assert agent.tool_names == ["run_command", "read_file", "write_file", "search_code", "calculator"]
    policy = CallPolicy([_call("calculator", expression="2**10"), _call("run_command", command="echo SOLVE")])
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    assert next(m["content"] for m in trajectory.messages if m["role"] == "tool") == "1024"
    assert trajectory.success
