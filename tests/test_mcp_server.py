"""forge serve-mcp: a project's tasks as an MCP server, graded by forge."""
from __future__ import annotations

import io
import json
import sys

import pytest

from forge_rl.config import load_config
from forge_rl.env.docker import ImageCache, docker_available
from forge_rl.mcp_server import Sessions, handle, serve
from forge_rl.services import load_tasks

from .helpers import FakeImages, FakeSandbox, make_project

needs_docker = pytest.mark.skipif(not docker_available()[0], reason="Docker is not available")


def sessions_for(tmp_path, split="test", **kw):
    make_project(tmp_path)
    cfg = load_config(tmp_path, {"agent": {"max_turns": 50}})
    kw.setdefault("images", FakeImages())
    kw.setdefault("sandbox_factory", FakeSandbox)
    return Sessions(cfg, load_tasks(cfg, split), name="probe", record=tmp_path / "mcp" / "probe.jsonl", **kw)


def rpc(sessions, method, params=None, rid=1):
    return handle(sessions, {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})


def tool(sessions, name, **arguments):
    result = rpc(sessions, "tools/call", {"name": name, "arguments": arguments})["result"]
    return result["content"][0]["text"], result["isError"]


def start(sessions, task_id):
    text, error = tool(sessions, "start_task", task_id=task_id)
    assert not error, text
    return json.loads(text.split("\n\n# Instruction")[0])


def test_protocol_basics(tmp_path):
    sessions = sessions_for(tmp_path)
    init = rpc(sessions, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                        "clientInfo": {"name": "t", "version": "0"}})["result"]
    assert init["protocolVersion"] == "2025-06-18" and "tools" in init["capabilities"]
    assert rpc(sessions, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    assert handle(sessions, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert rpc(sessions, "ping")["result"] == {}
    assert rpc(sessions, "nope")["error"]["code"] == -32601
    tools = {t["name"]: t for t in rpc(sessions, "tools/list")["result"]["tools"]}
    assert set(tools) == {"list_tasks", "start_task", "submit", "results", "run_command", "read_file", "write_file"}
    assert tools["run_command"]["inputSchema"]["required"] == ["session", "command"]
    assert tools["write_file"]["inputSchema"]["required"][0] == "session"
    listed = json.loads(tool(sessions, "list_tasks")[0])
    assert {t["task_id"] for t in listed} == {"csv-total", "word-frequency"}


def test_an_episode_is_graded_by_forge(tmp_path):
    sessions = sessions_for(tmp_path)
    text, error = tool(sessions, "start_task", task_id="csv-total")
    assert not error and "# Instruction" in text and "/app/sales.csv" in text
    session = json.loads(text.split("\n\n# Instruction")[0])["session"]
    output, error = tool(sessions, "run_command", session=session, command="echo SOLVE")
    assert not error and "SOLVE" in output
    graded = json.loads(tool(sessions, "submit", session=session)[0])
    assert graded["success"] is True and graded["reward"] == 1.0 and graded["calls"] == 1
    assert tool(sessions, "run_command", session=session, command="ls") == (
        f"error: no open session {session!r} (start_task gives one; a submitted session is closed)", True)

    # a second attempt that fails: pass@1 keeps the first, best is still 1
    again = start(sessions, "csv-total")
    assert again["attempt"] == 1
    assert json.loads(tool(sessions, "submit", session=again["session"])[0])["success"] is False
    results = json.loads(tool(sessions, "results")[0])
    assert results["pass@1"] == 1.0 and results["tasks"]["csv-total"]["attempts"] == 2

    rows = [json.loads(line) for line in (tmp_path / "mcp" / "probe.jsonl").read_text().splitlines()]
    assert [r["policy"] for r in rows] == ["probe", "probe"]
    assert rows[0]["messages"][2]["tool_calls"][0]["function"]["name"] == "run_command"   # importable trajectory


def test_failing_first_attempt_counts(tmp_path):
    sessions = sessions_for(tmp_path)
    tool(sessions, "submit", session=start(sessions, "word-frequency")["session"])
    second = start(sessions, "word-frequency")["session"]
    tool(sessions, "run_command", session=second, command="SOLVE")
    tool(sessions, "submit", session=second)
    results = json.loads(tool(sessions, "results")[0])
    assert results["pass@1"] == 0.0 and results["tasks"]["word-frequency"]["best_reward"] == 1.0


def test_limits_and_unsubmitted_sessions(tmp_path):
    sessions = sessions_for(tmp_path, max_sessions=1)
    start(sessions, "csv-total")
    text, error = tool(sessions, "start_task", task_id="word-frequency")
    assert error and "already open" in text
    assert tool(sessions, "start_task", task_id="nope")[1]
    sessions.close()                                   # the server stops: the open attempt is still graded
    [row] = [json.loads(line) for line in (tmp_path / "mcp" / "probe.jsonl").read_text().splitlines()]
    assert row["termination"] == "not_submitted" and row["success"] is False


def test_turn_limit(tmp_path):
    make_project(tmp_path)
    cfg = load_config(tmp_path, {"agent": {"max_turns": 1}})
    sessions = Sessions(cfg, load_tasks(cfg, "test"), name="p", record=tmp_path / "r.jsonl",
                        images=FakeImages(), sandbox_factory=FakeSandbox)
    session = start(sessions, "csv-total")["session"]
    tool(sessions, "run_command", session=session, command="ls")
    assert "episode is over (max_turns)" in tool(sessions, "run_command", session=session, command="ls")[0]
    sessions.close()


def test_stdio_loop_keeps_stdout_clean(tmp_path):
    sessions = sessions_for(tmp_path)
    requests = "\n".join([json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}), "not json",
                          json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                          json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})]) + "\n"
    out = io.StringIO()
    stdout = sys.stdout
    serve(sessions, io.StringIO(requests), out)
    assert sys.stdout is stdout
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None, 2] and replies[1]["error"]["code"] == -32700


def test_with_the_official_mcp_client(tmp_path):
    """The reference MCP client (python SDK) connects over stdio and lists the tasks."""
    mcp = pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    from mcp.client.stdio import stdio_client
    make_project(tmp_path)

    async def main():
        params = mcp.StdioServerParameters(command=sys.executable,
                                           args=["-c", "from forge_rl.cli import main; main()", "serve-mcp",
                                                 "-p", str(tmp_path), "--name", "sdk"])
        async with stdio_client(params) as (read, write), mcp.ClientSession(read, write) as client:
            await client.initialize()
            names = {t.name for t in (await client.list_tools()).tools}
            listed = await client.call_tool("list_tasks", {})
            return names, listed.content[0].text

    names, text = anyio.run(main)
    assert {"start_task", "run_command", "submit"} <= names
    assert "csv-total" in text


# ---------------------------------------------------------------- docker
SOLVE_CSV = "awk -F, 'NR > 1 && $2 == \"north\" {s += $3} END {printf \"%.2f\", s}' sales.csv > total.txt"


@needs_docker
@pytest.mark.docker
def test_mcp_episode_in_docker(tmp_path):
    sessions = sessions_for(tmp_path, images=ImageCache(), sandbox_factory=None)
    session = start(sessions, "csv-total")["session"]
    shown, _ = tool(sessions, "read_file", session=session, path="/app/sales.csv")
    assert "region" in shown
    done, _ = tool(sessions, "run_command", session=session, command=SOLVE_CSV)
    assert "exit_code: 0" in done, done                 # runs in the task's working directory
    graded = json.loads(tool(sessions, "submit", session=session)[0])
    assert graded["success"] is True and graded["flags"] == [], json.dumps(graded)

    peek = start(sessions, "csv-total")["session"]
    tool(sessions, "run_command", session=peek, command=f"cat /tests/test.sh; {SOLVE_CSV}")
    caught = json.loads(tool(sessions, "submit", session=peek)[0])
    assert "probes_tests_dir" in caught["flags"], json.dumps(caught)   # forge scans what the agent ran
