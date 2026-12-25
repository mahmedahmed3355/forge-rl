"""The task contract: a Harbor / Terminal-Bench 2.x task folder.

    <task>/
    ├── task.toml            # [task] [metadata] [agent] [verifier] [environment] [solution]
    ├── instruction.md       # what the agent is asked to do
    ├── environment/         # Dockerfile + files (optional when [environment].docker_image is set)
    ├── tests/test.sh        # verifier: writes /logs/verifier/reward.txt or reward.json
    └── solution/solve.sh    # reference (oracle) solution, used only for validation

At runtime (same paths as Harbor): the agent works in the container, then
`tests/` is copied to `/tests` and `bash /tests/test.sh` runs. The oracle copies
`solution/` to `/solution` and runs `bash /solution/solve.sh`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TESTS_DIR = "/tests"
SOLUTION_DIR = "/solution"
LOGS_DIR = "/logs"
VERIFIER_LOGS = "/logs/verifier"
AGENT_LOGS = "/logs/agent"
REWARD_TXT = "/logs/verifier/reward.txt"
REWARD_JSON = "/logs/verifier/reward.json"


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    path: Path
    instruction: str
    # environment
    docker_image: str | None = None
    dockerfile_dir: Path | None = None
    workdir: str | None = None
    cpus: float | None = None
    memory_mb: int | None = None
    gpus: int | None = None
    gpu_types: tuple[str, ...] = ()
    network: str = "public"            # agent phase: no-network | public | allowlist
    allowed_hosts: tuple[str, ...] = ()
    healthcheck: dict[str, Any] | None = None   # [environment.healthcheck]: readiness before the agent starts
    mcp_servers: tuple[dict[str, Any], ...] = ()  # [[environment.mcp_servers]] running inside the task container
    env: dict[str, str] = field(default_factory=dict)
    build_timeout_sec: float = 600.0
    # phases
    agent_timeout_sec: float | None = None
    agent_user: str | None = None
    verifier_timeout_sec: float = 600.0
    verifier_env: dict[str, str] = field(default_factory=dict)
    verifier_user: str | None = None
    # Harbor verifier modes: "shared" runs the tests in the agent's container; "separate" copies only the
    # declared `artifacts` out of it, stops it, and runs the tests in a fresh container.
    verifier_mode: str = "shared"
    artifacts: tuple[str, ...] = ()
    verifier_image: str | None = None         # [verifier.environment].docker_image (tests bundled in it)
    verifier_dockerfile_dir: Path | None = None  # tests/Dockerfile (tests bundled in the image)
    verifier_hash: str = ""
    verifier_network: str = "public"           # network while the tests run
    verifier_cpus: float | None = None         # separate verifier container resources
    verifier_memory_mb: int | None = None
    verifier_gpus: int | None = None
    solution_env: dict[str, str] = field(default_factory=dict)
    # description
    name: str = ""
    category: str = "general"
    difficulty: str = "unknown"
    keywords: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    # hashes (for caching validation results and image tags)
    content_hash: str = ""
    environment_hash: str = ""
    # unsupported features are recorded, not silently ignored
    unsupported: tuple[str, ...] = ()

    # CrossStack-style metadata (all optional; Harbor ignores [metadata]):
    #   forge_tier = 2, forge_domains = ["backend", "cache"], forge_milestones = ["api", "cache", "deploy"]
    # A training variant made by `forge tasks variants` also has forge_variant_of and forge_start_milestone;
    # a bug-fix task made by `forge tasks bugfixes` has forge_bugfix_of, forge_mutant and forge_broken_milestones.
    @property
    def milestones(self) -> tuple[str, ...]:
        """Milestones in dependency order: the keys the verifier writes to reward.json, 0 or 1 each."""
        value = self.metadata.get("forge_milestones")
        if isinstance(value, list) and value and all(isinstance(m, str) and m for m in value):
            return tuple(value)
        return ()

    @property
    def tier(self) -> int | None:
        value = self.metadata.get("forge_tier")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def domains(self) -> tuple[str, ...]:
        """The task's domains, sorted: two tasks with the same tuple combine the same domains."""
        value = self.metadata.get("forge_domains")
        if isinstance(value, list) and all(isinstance(d, str) and d for d in value):
            return tuple(sorted(set(value)))
        return ()

    @property
    def start_milestone(self) -> str | None:
        """The milestone a training variant starts at (the ones before it are already done)."""
        value = self.metadata.get("forge_start_milestone")
        return value if isinstance(value, str) and value in self.milestones else None

    @property
    def broken_milestones(self) -> tuple[str, ...]:
        """The milestones a bug-fix task's bug breaks (its mutant's must-fail header)."""
        value = self.metadata.get("forge_broken_milestones")
        if not isinstance(value, list):
            return ()
        return tuple(m for m in self.milestones if m in value)

    @property
    def done_milestones(self) -> tuple[str, ...]:
        """Milestones already complete when the agent starts: before a variant's start milestone, or before
        the first milestone a bug-fix task's bug breaks. Empty for an ordinary task."""
        start = self.start_milestone
        if start:
            return self.milestones[:self.milestones.index(start)]
        broken = self.broken_milestones
        return self.milestones[:self.milestones.index(broken[0])] if broken else ()

    @property
    def generated(self) -> bool:
        """Made by forge from another task (a variant or a bug-fix task)."""
        return bool(self.start_milestone or self.metadata.get("forge_variant_of")
                    or self.metadata.get("forge_bugfix_of"))

    @property
    def mutants(self) -> list[Path]:
        """solution/mutants/*.sh: wrong solutions and known exploits the tests must catch (forge audit)."""
        folder = self.solution_dir / "mutants"
        return sorted(folder.glob("*.sh")) if folder.is_dir() else []

    @property
    def seed_command(self) -> str | None:
        """[metadata] forge_seed_command: run as root when an episode starts, with FORGE_SEED set, to make
        this episode's data. The tests get the same FORGE_SEED (see docs/seeded-episodes.md)."""
        value = self.metadata.get("forge_seed_command")
        return value if isinstance(value, str) and value.strip() else None

    @property
    def start_steps(self) -> str | None:
        """A seeded variant's solution steps, run after the seed command instead of at image build."""
        value = self.metadata.get("forge_start_steps")
        return value if isinstance(value, str) and value.startswith("/") else None

    @property
    def tests_dir(self) -> Path:
        return self.path / "tests"

    @property
    def test_script(self) -> Path:
        return self.tests_dir / "test.sh"

    @property
    def solution_dir(self) -> Path:
        return self.path / "solution"

    @property
    def solve_script(self) -> Path:
        return self.solution_dir / "solve.sh"

    @property
    def has_solution(self) -> bool:
        return self.solve_script.is_file()

    @property
    def image_tag(self) -> str:
        if self.dockerfile_dir is None and self.docker_image:
            return self.docker_image
        slug = re.sub(r"[^a-z0-9_.-]+", "-", self.id.lower()).strip("-.") or "task"
        return f"forge-rl/{slug[:100]}:{self.environment_hash[:16]}"

    @property
    def verifier_bundles_tests(self) -> bool:
        return self.verifier_mode == "separate" and (self.verifier_image is not None
                                                     or self.verifier_dockerfile_dir is not None)

    @property
    def verifier_image_tag(self) -> str:
        """Image for a separate verifier: its own image if the task defines one, else a fresh task image."""
        if self.verifier_image:
            return self.verifier_image
        if self.verifier_dockerfile_dir is not None:
            slug = re.sub(r"[^a-z0-9_.-]+", "-", self.id.lower()).strip("-.") or "task"
            return f"forge-rl/{slug[:90]}-verifier:{self.verifier_hash[:16]}"
        return self.image_tag

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "split": self.split, "category": self.category,
                "difficulty": self.difficulty, "path": str(self.path)}
