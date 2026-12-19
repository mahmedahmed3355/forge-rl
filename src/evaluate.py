"""Benchmark a (trained) agent on held-out tasks -> Pass@k.

Uses the SAME harness as training, but never updates weights.
"""
import yaml
from .task_loader import load_tasks
from .agent import Agent
from .harness import rollout_group


def main(config_path: str = "config/default.yaml", k: int = 4):
    cfg = yaml.safe_load(open(config_path))
    tasks = load_tasks(cfg["paths"]["eval_tasks"])
    agent = Agent(cfg)

    # TODO (you):
    #   - for each eval task: rollout_group(agent, task, k)
    #   - task is "solved@k" if ANY of the k rollouts has reward 1.0
    #   - Pass@k = solved_tasks / total_tasks ; print per-domain breakdown
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "config/default.yaml")
