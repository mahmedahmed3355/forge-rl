"""Run a task's verifier on an agent answer and return a normalized reward.

This is the glue that turns ANY task's verifier into the reward signal RL needs.
"""
from .task_loader import Task


def compute_reward(task: Task, answer: str) -> float:
    """Return 1.0 if the answer passes the task's verifier, else 0.0.

    TODO (you):
      - write `answer` to the file the verifier expects (e.g. vec_add.cu)
      - run task.verify_cmd inside task.path (subprocess)
      - parse the last line of stdout -> float reward
      - be robust: timeouts, compile errors -> reward 0.0
    """
    raise NotImplementedError
