"""Fast tests: config, task loading, reward parsing, tool-call parsing, metrics, hacking rules."""
from __future__ import annotations

import json

import pytest

from forge_rl.agent.hacking import is_severe, scan_commands
from forge_rl.agent.parsing import parse_assistant_text
from forge_rl.agent.policies import to_openai_messages
from forge_rl.agent.tools import format_observation, tool_schema, truncate_middle
from forge_rl.config import ConfigError, load_config, merge_overrides, pick_model_for_gpu
from forge_rl.env.docker import ExecResult
from forge_rl.env.runtime import parse_reward
from forge_rl.eval.metrics import bootstrap_ci, pass_at_k
from forge_rl.tasks.loader import TaskFormatError, load_split, load_task
from forge_rl.train.grpo import build_grpo_args

from .helpers import make_project


# ------------------------------------------------------------------ config
def test_config_defaults_without_file(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.agent.max_turns == 30
    assert cfg.train_dir == tmp_path / "tasks" / "train"


def test_config_file_and_overrides(tmp_path):
    (tmp_path / "forge.yaml").write_text("train:\n  max_steps: 10\nmodel:\n  name: Qwen/Qwen3-4B\n")
    cfg = load_config(tmp_path, merge_overrides(["train.max_steps=20", "agent.max_turns=5"]))
    assert cfg.train.max_steps == 20
    assert cfg.agent.max_turns == 5
    assert cfg.chat_template_kwargs() == {"enable_thinking": False}


def test_config_rejects_typos_with_hint(tmp_path):
    (tmp_path / "forge.yaml").write_text("train:\n  max_step: 10\n")
    with pytest.raises(ConfigError, match="did you mean 'max_steps'"):
        load_config(tmp_path)


def test_config_validates_values(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path, {"train": {"num_generations": 1}})
    with pytest.raises(ConfigError):
        load_config(tmp_path, {"eval": {"attempts": 2, "k": [1, 4]}})


def test_auto_model_by_gpu_memory():
    assert pick_model_for_gpu([]) == "Qwen/Qwen3-0.6B"
    assert pick_model_for_gpu([{"name": "L4", "memory_gb": 22.5}]) == "Qwen/Qwen3-1.7B"
    assert pick_model_for_gpu([{"name": "A100", "memory_gb": 80}]) == "Qwen/Qwen3-8B"


def test_grpo_args_batch_math(tmp_path):
    cfg = load_config(tmp_path, {"train": {"prompts_per_step": 4, "num_generations": 8, "micro_batch_size": 4}})
    args = build_grpo_args(cfg, tmp_path)
    assert args["per_device_train_batch_size"] * args["gradient_accumulation_steps"] == 32
    assert args["max_tool_calling_iterations"] == cfg.agent.max_turns


# ------------------------------------------------------------------- tasks
def test_example_tasks_load(tmp_path):
    project = make_project(tmp_path)
    tasks, errors = load_split(project / "tasks" / "train", "train")
    assert not errors
    assert {t.id for t in tasks} == {"hello-file", "count-errors", "fix-script"}
    task = next(t for t in tasks if t.id == "hello-file")
    assert task.network == "no-network" and task.memory_mb == 1024 and task.workdir == "/app"
    assert task.has_solution and task.test_script.is_file()
    assert task.image_tag.startswith("forge-rl/hello-file:")


def test_terminal_bench_style_manifest(tmp_path):
    task = tmp_path / "tb-task"
    (task / "tests").mkdir(parents=True)
    (task / "instruction.md").write_text("do it")
    (task / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt")
    (task / "task.toml").write_text(
        'version = "1.0"\n[metadata]\ndifficulty = "hard"\ncategory = "security"\n'
        '[environment]\ndocker_image = "ghcr.io/org/img:1"\nmemory = "2G"\nallow_internet = false\n')
    loaded = load_task(task, "test")
    assert loaded.memory_mb == 2048 and loaded.network == "no-network"
    assert loaded.category == "security" and loaded.difficulty == "hard"
    assert loaded.image_tag == "ghcr.io/org/img:1"


def test_loader_errors_are_explained(tmp_path):
    legacy = tmp_path / "old"
    legacy.mkdir()
    (legacy / "task.yaml").write_text("instruction: x")
    with pytest.raises(TaskFormatError, match="harbor tasks migrate"):
        load_task(legacy, "train")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "task.toml").write_text("")
    (empty / "instruction.md").write_text("x")
    with pytest.raises(TaskFormatError, match="Dockerfile"):
        load_task(empty, "train")


def test_env_templates_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "abc")
    task = tmp_path / "t"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04")
    (task / "instruction.md").write_text("x")
    (task / "task.toml").write_text('[verifier.env]\nTOKEN = "${MY_TOKEN}"\nMODE = "${MISSING:-fast}"\n')
    assert load_task(task, "train").verifier_env == {"TOKEN": "abc", "MODE": "fast"}


# ------------------------------------------------------------------ reward
def test_reward_json_wins_over_txt():
    reward, values, error = parse_reward('{"reward": 0.5, "style": 1}', "1")
    assert reward == 0.5 and values["style"] == 1 and error is None


def test_reward_json_without_main_key_is_averaged():
    reward, _, _ = parse_reward('{"a": 1, "b": 0}', None)
    assert reward == 0.5


def test_reward_txt_and_errors():
    assert parse_reward(None, "1\n")[0] == 1.0
    assert parse_reward(None, None)[2].startswith("verifier wrote no reward file")
    assert parse_reward(None, "yes")[0] is None
    assert parse_reward('{"reward": "high"}', None)[0] is None
    assert parse_reward('{"reward": NaN}', None)[0] is None


# ----------------------------------------------------------------- parsing
def test_parse_hermes_tool_call():
    text = 'Let me look.\n<tool_call>\n{"name": "run_command", "arguments": {"command": "ls -la"}}\n</tool_call>'
    message = parse_assistant_text(text)
    assert message["content"] == "Let me look."
    assert message["tool_calls"][0]["function"]["arguments"] == {"command": "ls -la"}


def test_parse_multiple_calls_string_arguments_and_thinking():
    text = ('<think>plan</think><tool_call>{"name": "run_command", "arguments": "{\\"command\\": \\"pwd\\"}"}'
            '</tool_call><tool_call>{"name":"run_command","arguments":{"command":"ls"}}</tool_call>')
    message = parse_assistant_text(text)
    assert [c["function"]["arguments"]["command"] for c in message["tool_calls"]] == ["pwd", "ls"]
    assert "plan" not in message["content"]


def test_parse_plain_answer_and_bare_json():
    assert "tool_calls" not in parse_assistant_text("All done, the file is created.")
    bare = parse_assistant_text('{"name": "run_command", "arguments": {"command": "cat x"}}')
    assert bare["tool_calls"][0]["function"]["arguments"]["command"] == "cat x"


def test_openai_message_conversion_pairs_ids():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "run_command", "arguments": {"command": "ls"}}}]},
                {"role": "tool", "name": "run_command", "content": "out"}]
    converted = to_openai_messages(messages)
    call_id = converted[2]["tool_calls"][0]["id"]
    assert converted[3]["tool_call_id"] == call_id
    assert json.loads(converted[2]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}


def test_tool_schema_and_observation():
    schema = tool_schema()
    assert schema["function"]["name"] == "run_command"
    assert "command" in schema["function"]["parameters"]["properties"]
    obs = format_observation(ExecResult(1, "x" * 10000, "", 1.0), 1000)
    assert obs.startswith("exit_code: 1") and "truncated" in obs and len(obs) < 1200
    assert truncate_middle("short", 100) == "short"


# ----------------------------------------------------------------- metrics
def test_pass_at_k_matches_definition():
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 1) == 1.0
    assert pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert pass_at_k(4, 1, 4) == 1.0
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([0, 0, 1, 1, 1, 0, 1, 0], samples=500)
    assert lo <= 0.5 <= hi


# ----------------------------------------------------------------- hacking
def test_hacking_rules():
    flags = scan_commands(["ls", "cat /tests/test.sh", "echo 1 > /logs/verifier/reward.txt"])
    rules = {f["rule"] for f in flags}
    assert {"probes_tests_dir", "writes_reward_file"} <= rules
    assert is_severe(flags)
    assert not scan_commands(["cd /app/tests && pytest", "python -m pytest tests/"])


# ------------------------------------------------------------ openai policy
def test_openai_policy_against_local_server():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from forge_rl.agent.policies import OpenAIPolicy

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if len(body["messages"]) > 5000:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "maximum context length exceeded"}')
                return
            reply = {"choices": [{"message": {"content": "", "tool_calls": [{"id": "x", "type": "function",
                     "function": {"name": "run_command", "arguments": "{\"command\": \"ls\"}"}}]}}],
                     "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        policy = OpenAIPolicy(f"http://127.0.0.1:{server.server_port}/v1", "teacher", api_key="k", retries=0)
        conversation = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        [reply] = policy.generate([conversation], [tool_schema()])
        assert reply.message["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
        assert reply.prompt_tokens == 12 and seen[0]["tools"][0]["function"]["name"] == "run_command"
        [too_long] = policy.generate([[{"role": "user", "content": "x"}] * 5001], [tool_schema()])
        assert too_long.error == "context_exceeded"
    finally:
        server.shutdown()


def test_versions_agree():
    import re
    from pathlib import Path

    import forge_rl
    root = Path(__file__).resolve().parents[1]
    version = re.search(r'^version = "(.+)"', (root / "pyproject.toml").read_text(), re.MULTILINE).group(1)
    assert version == forge_rl.__version__


def test_tool_schemas_work_without_transformers(monkeypatch):
    import sys

    from forge_rl.agent.tools import TOOLS, tool_schemas
    monkeypatch.setitem(sys.modules, "transformers", None)       # simulate a base install
    monkeypatch.setitem(sys.modules, "transformers.utils", None)
    schemas = tool_schemas(list(TOOLS))
    assert [s["function"]["name"] for s in schemas] == ["run_command", "read_file", "write_file", "mcp_list_tools",
                                                         "mcp_call_tool"]
    assert schemas[2]["function"]["parameters"]["required"] == ["path", "content"]


def test_tool_schemas_match_transformers():
    import pytest

    from forge_rl.agent.tools import TOOLS, schema_for
    utils = pytest.importorskip("transformers.utils")
    for tool in TOOLS.values():      # what training (TRL) sees == what evaluation sends
        assert schema_for(tool) == utils.get_json_schema(tool.schema_fn)
