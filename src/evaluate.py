"""Evaluate a model on held-out tasks without updating its weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .agent import Agent
from .harness import rollout_group
from .task_loader import load_tasks


def evaluate(config_path: str = "config/default.yaml", k: int = 4) -> dict:
    if k < 1:
        raise ValueError("k must be at least 1")
    with Path(config_path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    tasks = load_tasks(cfg["paths"]["eval_tasks"], expected_split="eval")
    if not tasks:
        raise ValueError("No evaluation tasks found; refusing to report a misleading score")
    # Prefer the trained GRPO adapter when it exists; otherwise evaluate the base model.
    adapter_path = Path(cfg["paths"].get("output_dir", "outputs")) / "grpo" / "final"
    if adapter_path.is_dir():
        cfg["model"]["adapter_path"] = str(adapter_path)
    agent = Agent(cfg)
    rows = []
    for task in tasks:
        group = rollout_group(agent, task, k)
        rewards = [reward for _, reward in group]
        rows.append({
            "task_id": task.id, "domain": task.domain,
            "solved": any(reward >= 1.0 for reward in rewards),
            "rewards": rewards,
        })
    total = len(rows)
    solved = sum(row["solved"] for row in rows)
    by_domain: dict[str, dict[str, int]] = {}
    for row in rows:
        item = by_domain.setdefault(row["domain"], {"solved": 0, "total": 0})
        item["total"] += 1
        item["solved"] += int(row["solved"])
    report = {
        "model": cfg["model"]["name"], "k": k,
        "pass_at_k": solved / total, "solved": solved, "total": total,
        "by_domain": {key: {**value, "pass_rate": value["solved"] / value["total"]}
                      for key, value in sorted(by_domain.items())},
        "tasks": rows,
    }
    output = Path(cfg["paths"].get("output_dir", "outputs"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="config/default.yaml")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.config, args.k)


if __name__ == "__main__":
    main()
