"""RL training (RLVR) via TRL GRPOTrainer. Updates the agent's weights.

The flow:
  tasks/train -> harness.rollout_group -> (trajectories, rewards) -> GRPO update -> repeat
"""
import yaml
from .task_loader import load_tasks
from .agent import Agent


def main(config_path: str = "config/default.yaml"):
    cfg = yaml.safe_load(open(config_path))
    tasks = load_tasks(cfg["paths"]["train_tasks"])
    agent = Agent(cfg)

    # TODO (you):
    #   - define a reward function TRL can call: prompt -> completion -> reward
    #     (reuse src.reward.compute_reward against the matching task)
    #   - configure GRPOConfig (lr, batch_size, num_generations=num_samples, LoRA)
    #   - GRPOTrainer(model, reward_funcs=..., train_dataset=prompts).train()
    #   - save the adapter to cfg["paths"]["output_dir"]
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "config/default.yaml")
