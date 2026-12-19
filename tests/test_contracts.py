"""Fast, hardware-independent tests for the task contract and reward runner."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.task_loader import load_task, load_tasks
from src.reward import compute_reward


def test_example_task_loads_and_matches_split():
    tasks = load_tasks(ROOT / "tasks/train", expected_split="train")
    assert [task.id for task in tasks] == ["example-cuda-vecadd"]
    assert tasks[0].domain == "cuda"


def test_loader_rejects_wrong_split():
    with pytest.raises(ValueError, match="expected 'eval'"):
        load_task(ROOT / "tasks/train/example-cuda-vecadd", expected_split="eval")


def test_loader_rejects_path_traversal(tmp_path):
    task_dir = tmp_path / "bad"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("do a thing")
    (task_dir / "task.toml").write_text(
        'id="bad"\ndomain="test"\ndifficulty="easy"\nsplit="train"\n'
        'verify_cmd="true"\nanswer_file="../escape.txt"\n'
    )
    with pytest.raises(ValueError, match="inside the task directory"):
        load_task(task_dir)


def test_reward_requires_submission(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("test")
    (task_dir / "task.toml").write_text(
        'id="reward-test"\ndomain="test"\ndifficulty="easy"\nsplit="train"\n'
        'verify_cmd="echo 1.0"\n'
    )
    task = load_task(task_dir)
    result = compute_reward(task)
    assert result.reward == 0.0
    assert not result.passed


def test_reward_accepts_numeric_verifier_result(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "instruction.md").write_text("test")
    (task_dir / "task.toml").write_text(
        'id="reward-test"\ndomain="test"\ndifficulty="easy"\nsplit="train"\n'
        'verify_cmd="echo 1.0"\n'
    )
    task = load_task(task_dir)
    task.answer_path.write_text("artifact")
    result = compute_reward(task)
    assert result.reward == 1.0
    assert result.passed
