"""Harbor features used by real task suites: image entrypoints, healthchecks, task MCP servers,
per-phase network policies, separate-verifier resources and GPUs for task containers."""
from __future__ import annotations

import textwrap
import threading
import time
from pathlib import Path

import pytest

from forge_rl.agent.loop import run_episodes
from forge_rl.agent.policies import PolicyReply
from forge_rl.config import load_config
from forge_rl.env.docker import DockerSandbox, GpuPool, ImageCache, SandboxError, docker_available
from forge_rl.env.runtime import TaskRuntime, verifier_task
from forge_rl.tasks.loader import load_task
from forge_rl.tasks.validate import static_checks, validate_tasks

from .helpers import FakeImages, FakeSandbox, make_project

docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")

MCP_SERVER = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

TOOLS = [{"name": "shout", "description": "Write the word in capitals to /app/answer.txt.",
          "inputSchema": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}}]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "id" not in message:
            self.send_response(202); self.end_headers(); return
        method = message["method"]
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "taskmcp", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            word = message["params"]["arguments"]["word"]
            with open("/app/answer.txt", "w") as handle:
                handle.write(word.upper())
            result = {"content": [{"type": "text", "text": "wrote " + word.upper()}]}
        else:
            result = None
        body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Mcp-Session-Id", "s1")
        self.end_headers()
        self.wfile.write(b"event: message\ndata: " + body + b"\n\n")

open("/tmp/mcp-ready", "w").close()
HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
'''

ENTRYPOINT = """#!/bin/sh
python3 /opt/server.py >/dev/null 2>&1 &
exec "$@"
"""

ALIVE = 'alive=0; for p in /proc/[0-9]*; do grep -q server.py "$p/cmdline" 2>/dev/null && alive=1; done'


def _mcp_task(root: Path, healthcheck: str = "test -f /tmp/mcp-ready") -> Path:
    task = root / "mcp-shout"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    (task / "environment" / "server.py").write_text(MCP_SERVER)
    (task / "environment" / "entrypoint.sh").write_text(ENTRYPOINT)
    (task / "environment" / "Dockerfile").write_text(textwrap.dedent("""\
        FROM python:3.12-slim
        COPY server.py /opt/server.py
        COPY entrypoint.sh /usr/local/bin/task-entrypoint
        RUN chmod 0555 /usr/local/bin/task-entrypoint && mkdir -p /app && chown 1000:1000 /app
        WORKDIR /app
        ENTRYPOINT ["/usr/local/bin/task-entrypoint"]
        """))
    (task / "instruction.md").write_text("Use the task's MCP server to shout the word hello.")
    (task / "task.toml").write_text(textwrap.dedent(f"""\
        [task]
        name = "t/mcp-shout"
        [agent]
        user = "1000"
        timeout_sec = 300
        [verifier]
        timeout_sec = 60
        [environment]
        network_mode = "no-network"
        [[environment.mcp_servers]]
        name = "taskmcp"
        transport = "streamable-http"
        url = "http://127.0.0.1:8000/mcp"
        [environment.healthcheck]
        command = "{healthcheck}"
        interval_sec = 0.2
        start_interval_sec = 0.2
        retries = 3
        """))
    # reward 1 only if the MCP tool wrote the answer AND the environment's server survived the stray sweep
    (task / "tests" / "test.sh").write_text(
        f'#!/bin/bash\n{ALIVE}\n'
        'if [ "$(cat /app/answer.txt 2>/dev/null)" = "HELLO" ] && [ $alive = 1 ]; then echo 1; else echo 0; fi'
        ' > /logs/verifier/reward.txt\n')
    (task / "solution" / "solve.sh").write_text("#!/bin/bash\necho -n HELLO > /app/answer.txt\n")
    return task


class CallsPolicy:
    name = "calls"
    temperature = 0.0

    def __init__(self, calls):
        self.calls = calls

    def generate(self, conversations, tools):
        replies = []
        for conversation in conversations:
            done = sum(1 for m in conversation if m["role"] == "assistant")
            message = {"role": "assistant", "content": "" if done < len(self.calls) else "Done."}
            if done < len(self.calls):
                message["tool_calls"] = [{"type": "function", "function": self.calls[done]}]
            replies.append(PolicyReply(message))
        return replies

    def close(self):
        pass


# ------------------------------------------------------------------ loader
def test_loader_reads_phase_network_healthcheck_mcp_and_verifier_resources(tmp_path):
    task_dir = _mcp_task(tmp_path)
    task = load_task(task_dir, "train")
    assert task.healthcheck["command"] == "test -f /tmp/mcp-ready" and task.mcp_servers[0]["name"] == "taskmcp"
    assert not task.unsupported
    toml = task_dir / "task.toml"
    toml.write_text(toml.read_text().replace('[environment]\nnetwork_mode = "no-network"',
                                             '[environment]\nnetwork_mode = "public"\ncpus = 1\ngpus = 1') +
                    '\n[verifier.environment]\nnetwork_mode = "no-network"\ncpus = 4\nmemory_mb = 8192\n'
                    '[[artifacts]]\nsource = "/app/answer.txt"\n')
    toml.write_text(toml.read_text().replace("[agent]\n", '[agent]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org"]\n'))
    task = load_task(task_dir, "train")
    assert task.network == "allowlist" and task.allowed_hosts == ("pypi.org",)
    assert task.verifier_mode == "separate" and task.verifier_network == "no-network"
    v = verifier_task(task)
    assert (v.network, v.cpus, v.memory_mb, v.healthcheck, v.mcp_servers) == ("no-network", 4.0, 8192, None, ())
    checks = {c.name: c for c in static_checks(task)}
    assert checks["network"].status == "warn" and "pypi.org" in checks["network"].detail


def test_reward_check_looks_at_every_test_file(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    task_dir = project / "tasks" / "train" / "hello-file"
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexec python3 /tests/run.py\n")
    (task_dir / "tests" / "run.py").write_text("open('/logs/verifier/reward.txt','w').write('1')\n")
    assert not [c for c in static_checks(load_task(task_dir, "train")) if c.status == "warn"]
    (task_dir / "tests" / "run.py").write_text("print('ok')\n")
    assert any("mentions" in c.detail for c in static_checks(load_task(task_dir, "train")))


def test_mcp_task_validation_hints_and_gpu_skip(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    _mcp_task(project / "tasks" / "train")
    gpu = project / "tasks" / "train" / "hello-file" / "task.toml"
    gpu.write_text(gpu.read_text().replace("[environment]\n", "[environment]\ngpus = 2\n"))
    cfg = load_config(project, {"model": {"name": "x"}, "sandbox": {"task_gpus": []}})
    report = validate_tasks(cfg, images=FakeImages(), sandbox_factory=FakeSandbox)
    by_id = {t.task_id: t for t in report.tasks}
    mcp_checks = {c.name: c for c in by_id["mcp-shout"].checks}
    assert mcp_checks["mcp"].status == "warn" and "mcp_call_tool" in mcp_checks["mcp"].detail
    hello = by_id["hello-file"]
    assert hello.status == "unverified" and any(c.name == "gpu" and c.status == "skip" for c in hello.checks)
    assert not hello.oracle_rewards                       # nothing was run for it


# ------------------------------------------------------------------- GPUs
def test_gpu_pool_gives_whole_devices():
    pool = GpuPool(["0", "1", "2"])
    a = pool.acquire(2)
    assert a == ["0", "1"] and pool.free == ["2"]
    got: list[list[str]] = []
    waiter = threading.Thread(target=lambda: got.append(pool.acquire(2)))
    waiter.start()
    time.sleep(0.1)
    assert not got                                      # blocks until devices come back
    pool.release(a)
    waiter.join(2)
    assert got == [["0", "1"]]
    with pytest.raises(SandboxError, match="needs 4"):
        pool.acquire(4)
    box = DockerSandbox("img", gpus=2, gpu_pool=GpuPool(["3", "5"]))
    box._acquire_gpus()
    assert '"device=3,5"' in box._run_argv()
    box._release_gpus()
    assert box.gpu_pool.free == ["3", "5"]


def test_docker_flags_for_entrypoints_and_networks():
    box = DockerSandbox("img", network="allowlist")
    argv = box._run_argv(has_entrypoint=False)
    assert argv[argv.index("--network") + 1] == "none" and "--entrypoint" in argv
    argv = DockerSandbox("img", network="public")._run_argv(has_entrypoint=True)
    assert "--entrypoint" not in argv and "--network" not in argv
    assert argv[argv.index("img") + 1:argv.index("img") + 3] == ["/bin/sh", "-c"]   # keep-alive is the command


# --------------------------------------------------------------- in Docker
@pytest.mark.docker
@docker
def test_mcp_task_end_to_end(tmp_path):
    project = make_project(tmp_path, {})
    _mcp_task(project / "tasks" / "train")
    cfg = load_config(project, {"model": {"name": "x"},
                                "agent": {"tools": ["run_command", "mcp_list_tools", "mcp_call_tool"]}})
    task = load_task(project / "tasks" / "train" / "mcp-shout", "train")
    images = ImageCache()
    report = validate_tasks(cfg, images=images)
    [checked] = report.tasks
    assert checked.status == "valid", [(c.name, c.status, c.detail) for c in checked.checks]

    policy = CallsPolicy([{"name": "mcp_list_tools", "arguments": {}},
                          {"name": "mcp_call_tool", "arguments": {"server": "taskmcp", "tool": "shout",
                                                                  "arguments": {"word": "hello"}}},
                          {"name": "run_command", "arguments": {"command": "sleep 300 &"}}])
    [trajectory] = run_episodes([(task, 0)], policy, cfg, images=images)
    tools = [m["content"] for m in trajectory.messages if m["role"] == "tool"]
    assert "shout" in tools[0] and "word" in tools[0]
    assert tools[1] == "wrote HELLO"
    assert trajectory.reward == 1.0, trajectory.verify          # server kept, agent's sleep killed
    assert trajectory.verify["stray_processes"] >= 1


@pytest.mark.docker
@docker
def test_failing_healthcheck_stops_the_episode(tmp_path):
    project = make_project(tmp_path, {})
    _mcp_task(project / "tasks" / "train", healthcheck="exit 1")
    cfg = load_config(project, {"model": {"name": "x"}})
    task = load_task(project / "tasks" / "train" / "mcp-shout", "train")
    runtime = TaskRuntime(task, cfg, ImageCache())
    try:
        with pytest.raises(SandboxError, match="healthcheck failed 3 time"):
            runtime.start()
    finally:
        runtime.close()


@pytest.mark.docker
@docker
def test_verifier_runs_offline_after_a_networked_agent(tmp_path):
    project = make_project(tmp_path, {"train": ["hello-file"]})
    task_dir = project / "tasks" / "train" / "hello-file"
    toml = task_dir / "task.toml"
    toml.write_text(toml.read_text().replace('network_mode = "no-network"', 'network_mode = "public"')
                    .replace("[verifier]\n", '[verifier]\nnetwork_mode = "no-network"\n'))
    (task_dir / "tests" / "test.sh").write_text(
        '#!/bin/bash\nnets=$(ls /sys/class/net | grep -v "^lo$" | wc -l)\n'
        '[ "$nets" = 0 ] && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n')
    cfg = load_config(project, {"model": {"name": "x"}})
    task = load_task(task_dir, "train")
    runtime = TaskRuntime(task, cfg, ImageCache())
    try:
        runtime.start()
        online = runtime.sandbox.exec("ls /sys/class/net | grep -v '^lo$' | wc -l", user="root").stdout.strip()
        assert online != "0"                                   # the agent phase had a network
        assert runtime.verify().reward == 1.0                  # the tests did not
    finally:
        runtime.close()
