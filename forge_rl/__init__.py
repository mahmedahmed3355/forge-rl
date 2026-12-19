"""forge-rl: train terminal agents with reinforcement learning on your own Harbor tasks.

Python API::

    from forge_rl import Forge

    forge = Forge("my-agent")          # project directory with forge.yaml and tasks/
    report = forge.validate()          # are the tasks gradeable?
    run = forge.run()                  # validate -> baseline -> warm-up -> GRPO -> evaluate -> report
    print(forge.summary(run))
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__version__ = "0.2.0"


class Forge:
    def __init__(self, project: str | Path = ".", **overrides: Any):
        from .config import load_config
        self.project = Path(project).expanduser().resolve()
        self.overrides = overrides
        self.config = load_config(self.project, overrides or None)

    def validate(self, docker: bool = True):
        from .tasks.validate import validate_tasks
        report = validate_tasks(self.config, docker=docker)
        report.save(self.config.cache_dir / "validation.json")
        return report

    def run(self, name: str | None = None, stages: list[str] | None = None, isolate: bool = True):
        from .pipeline import Run, run_pipeline
        run = Run.create(self.config, name)
        run_pipeline(run, stages, isolate=isolate)
        return run

    def resume(self, name: str | None = None, stages: list[str] | None = None, isolate: bool = True):
        from .pipeline import Run, run_pipeline
        run = Run.open(self.project, name)
        run_pipeline(run, stages, isolate=isolate)
        return run

    def report(self, name: str | None = None) -> dict[str, Path]:
        from .pipeline import Run
        from .report.build import build_report
        return build_report(Run.open(self.project, name).dir)

    def summary(self, run=None) -> dict[str, Any]:
        """Headline numbers of a run (latest by default)."""
        from .pipeline import Run
        from .report.build import collect
        run = run or Run.open(self.project)
        data = collect(run.dir)
        return {"baseline_pass@1": (data.get("baseline") or {}).get("pass@1"),
                "final_pass@1": (data.get("final") or {}).get("pass@1"),
                "comparison": data.get("comparison"), "insights": data.get("insights")}


__all__ = ["Forge", "__version__"]
