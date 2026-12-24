"""forge import: terminus-2 trajectories -> forge warm-up rows, with the benchmark tasks kept out."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge_rl.cli import app
from forge_rl.importers import Guard, ImportReport, convert_terminus, import_rows, read_sft_rows

PROMPT = ("You are an AI assistant tasked with solving command-line tasks in a Linux environment. "
          "Format your response as JSON ...\n\nTask Description:\n{task}\n\nCurrent terminal state:\n"
          "Current Terminal Screen:\nroot@abc123:/app#\n")


def say(analysis, *keystrokes, complete=False):
    return {"role": "assistant", "content": json.dumps({
        "analysis": analysis, "plan": "", "task_complete": complete,
        "commands": [{"keystrokes": k, "duration": 0.1} for k in keystrokes]})}


def screen(text):
    return {"role": "user", "content": f"New Terminal Output:\n\n{text}\n"}


def row(task="Write the word hello to /app/answer.txt.", turns=None, **extra):
    turns = turns if turns is not None else [
        say("Look first.", "ls -la\n"),
        screen("root@abc123:/app# ls -la\ntotal 0"),
        say("Go into the project.", "cd project\n", "cat notes.txt\n"),
        screen("root@abc123:/app# cd project\nroot@abc123:/app/project# cat notes.txt\nhello"),
        say("Write it.", "echo hello > /app/answer.txt\n"),
        screen("root@abc123:/app/project# echo hello > /app/answer.txt"),
        say("Done.", complete=True),
        {"role": "user", "content": "Current terminal state:\nNew Terminal Output:\n\nAre you sure you want to "
                                    "mark the task as complete? ... include \"task_complete\": true again."},
        say("Confirming.", complete=True)]
    return {"conversations": [{"role": "user", "content": PROMPT.format(task=task)}, *turns],
            "agent": "terminus-2", "model": "some/teacher", "task": "t1", **extra}


def test_conversion():
    task, messages = convert_terminus(row(), max_turns=32, require_complete=True)
    assert task == "Write the word hello to /app/answer.txt."
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "tool",
                                             "assistant", "tool", "assistant"]
    commands = [m["tool_calls"][0]["function"]["arguments"]["command"] for m in messages if m.get("tool_calls")]
    # a standalone cd moves into the next commands: forge starts a fresh shell for each one
    assert commands == ["ls -la", "cd project && cat notes.txt", "cd project && echo hello > /app/answer.txt"]
    assert messages[3]["content"] == "total 0"                      # no prompt echo, no header
    assert messages[5]["content"] == "hello"
    assert messages[-1] == {"role": "assistant", "content": "Done."}   # the confirmation is folded away


@pytest.mark.parametrize(("turns", "reason"), [
    ([say("x", "export X=1\n"), screen(""), say("d", complete=True)], "depends on shell state"),
    ([say("x", "less file\n"), screen(""), say("x", "q"), screen(""), say("d", complete=True)], "interactive"),
    ([say("x", "sleep 100\n"), screen(""), say("x", "C-c\n"), screen(""), say("d", complete=True)], "interactive"),
    ([{"role": "assistant", "content": "I will run ls"}, screen("")], "not JSON"),
    ([say("x", "ls\n"), screen("")], "never marked complete"),
    ([say("d", complete=True)], "no commands"),
])
def test_unusable_trajectories(turns, reason):
    report = ImportReport()
    assert list(import_rows([row(turns=turns)], report=report)) == []
    assert any(reason in key for key in report.dropped), report.dropped


def test_filters_and_contamination(tmp_path):
    bench = tmp_path / "bench" / "tasks" / "orders-api"
    bench.mkdir(parents=True)
    instruction = ("Orders service has three open tickets. Fix them so the service matches docs/SPEC.md. Some "
                   "order totals are off by a cent or two, and orders with a coupon are wrong.")
    (bench / "instruction.md").write_text(instruction)
    guard = Guard.from_folders([tmp_path / "bench"])
    rows = [row(), row(),                                              # the second is a duplicate
            row(task="Please help: " + instruction + " Thanks."),     # the benchmark task, reworded around
            row(task="Count the lines of /app/log.txt.", note="CROSSSTACK-BENCH CANARY 286a"),
            row(task="Make a directory."),
            row(task="Too long", turns=[t for _ in range(4) for t in (say("x", "ls\n"), screen(""))]
                + [say("d", complete=True)])]
    report = ImportReport()
    kept = list(import_rows(rows, guard=guard, max_turns=3, report=report))
    assert [k["messages"][1]["content"] for k in kept] == ["Write the word hello to /app/answer.txt.",
                                                          "Make a directory."]
    assert report.dropped == {"duplicate": 1, "overlaps a benchmark task": 2, "more than 3 commands": 1}
    assert report.contaminated == {"orders-api": 1, "canary: CROSSSTACK-BENCH CANARY": 1}
    assert kept[0]["source"] == {"task": "t1", "model": "some/teacher", "agent": "terminus-2"}
    assert json.loads(kept[0]["tools"])[0]["function"]["name"] == "run_command"

    scored = [row(task="a", reward=1.0), row(task="b", reward=0.0), row(task="c")]
    report = ImportReport()
    assert len(list(import_rows(scored, min_reward=1.0, report=report))) == 1
    assert report.dropped == {"reward below 1": 1, "no reward": 1}


def test_cli_and_warmup_data(tmp_path):
    source = tmp_path / "traces.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in (row(), row(task="Make a directory."))) + "\n")
    out = tmp_path / "data" / "sft.jsonl"
    result = CliRunner().invoke(app, ["import", str(source), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "kept 2" in result.output and "no --against folders" in result.output
    rows = read_sft_rows(out)
    assert len(rows) == 2 and set(rows[0]) == {"messages", "tools"}
    assert json.loads(out.with_suffix(".report.json").read_text())["kept"] == 2

    from forge_rl.config import load_config
    from forge_rl.pipeline import _warmup_wanted
    cfg = load_config(tmp_path, {"warmup": {"data": str(out)}})
    wanted, reason = _warmup_wanted(cfg, run=None)                      # type: ignore[arg-type]
    assert wanted and "imported data" in reason
    off = load_config(tmp_path, {"warmup": {"data": str(out), "enabled": "false"}})
    assert _warmup_wanted(off, run=None)[0] is False                     # type: ignore[arg-type]


@pytest.mark.slow
def test_imported_rows_train(tmp_path):
    """TRL's SFTTrainer takes the imported rows (chat template with tool calls) on a tiny local model."""
    pytest.importorskip("trl")
    from forge_rl.config import load_config
    from forge_rl.train.sft import run_sft

    from .test_trl_smoke import _tiny_model
    rows = [{k: v for k, v in r.items() if k != "source"}
            for r in import_rows([row(), row(task="Make a directory.")])]
    cfg = load_config(tmp_path, {"warmup": {"epochs": 1, "max_length": 2048, "gradient_accumulation_steps": 1}})
    adapter = run_sft(cfg, rows, str(_tiny_model(tmp_path / "tiny")), tmp_path / "sft", log=lambda *_: None)
    assert Path(adapter).is_dir()
