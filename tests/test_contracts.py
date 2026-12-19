"""Validate that every task follows the contract, and the oracle=1 / no-op=0 controls.

Run: pytest tests/
"""


def test_every_task_has_required_files():
    """Each task folder must have task.toml, instruction.md, tests/.

    TODO (you): walk tasks/train and tasks/eval, assert the files exist.
    """
    pass


def test_oracle_scores_one_and_noop_scores_zero():
    """Oracle solution -> reward 1.0 ; untouched start -> reward 0.0.

    TODO (you): for each task, run oracle_cmd then verify (expect 1.0),
    and verify with no change (expect 0.0). Needs a GPU for CUDA tasks.
    """
    pass
