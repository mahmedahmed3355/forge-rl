"""Load Harbor-format task folders into `Task` objects."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .model import Task


class TaskFormatError(ValueError):
    pass


@dataclass
class LoadError:
    path: Path
    message: str


_SIZE = re.compile(r"^\s*([\d.]+)\s*([kmgt]?)i?b?\s*$", re.IGNORECASE)
_ENV_TEMPLATE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _size_to_mb(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    match = _SIZE.match(str(value))
    if not match:
        raise TaskFormatError(f"cannot parse size {value!r}")
    number, unit = float(match.group(1)), match.group(2).lower()
    factor = {"": 1, "k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}[unit]
    return int(number * factor)


def resolve_env(values: dict[str, Any] | None) -> dict[str, str]:
    """Resolve Harbor's ${VAR} / ${VAR:-default} templates from the host environment."""
    resolved = {}
    for key, raw in (values or {}).items():
        text = str(raw)
        resolved[str(key)] = _ENV_TEMPLATE.sub(
            lambda m: os.environ.get(m.group(1), m.group(2) or ""), text)
    return resolved


def hash_tree(root: Path, exclude_dirs: tuple[str, ...] = (".git", "__pycache__")) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        if any(part in exclude_dirs for part in rel.parts):
            continue
        digest.update(rel.as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _network(env_tbl: dict[str, Any]) -> str:
    mode = env_tbl.get("network_mode")
    if mode:
        mode = str(mode).lower()
        if mode not in ("no-network", "public", "allowlist"):
            raise TaskFormatError(f"unknown network_mode {mode!r}")
        return mode
    allow = env_tbl.get("allow_internet")
    if allow is False:
        return "no-network"
    return "public"


def load_task(task_dir: str | Path, split: str) -> Task:
    path = Path(task_dir).expanduser().resolve()
    if not path.is_dir():
        raise TaskFormatError(f"not a directory: {path}")
    manifest = path / "task.toml"
    if not manifest.is_file():
        if (path / "task.yaml").is_file():
            raise TaskFormatError(
                "legacy Terminal-Bench 1.x task (task.yaml). Convert it to the Harbor format with "
                "`harbor tasks migrate --input <old_tasks> --output <new_tasks>`")
        raise TaskFormatError("task.toml not found")
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise TaskFormatError(f"task.toml is not valid TOML: {exc}") from exc

    instruction_file = path / "instruction.md"
    if not instruction_file.is_file():
        raise TaskFormatError("instruction.md not found")
    instruction = instruction_file.read_text(encoding="utf-8").strip()
    if not instruction:
        raise TaskFormatError("instruction.md is empty")

    task_tbl = data.get("task") or {}
    meta = data.get("metadata") or {}
    agent_tbl = data.get("agent") or {}
    verifier_tbl = data.get("verifier") or {}
    env_tbl = data.get("environment") or {}
    solution_tbl = data.get("solution") or {}

    name = str(task_tbl.get("name") or path.name)
    task_id = name.split("/")[-1].strip() or path.name
    keywords = tuple(str(k) for k in (task_tbl.get("keywords") or meta.get("tags") or []))
    category = str(meta.get("category") or (keywords[0] if keywords else "general"))
    difficulty = str(meta.get("difficulty") or "unknown")

    env_dir = path / "environment"
    dockerfile_dir = env_dir if (env_dir / "Dockerfile").is_file() else None
    docker_image = env_tbl.get("docker_image")
    unsupported: list[str] = []
    if dockerfile_dir is None and not docker_image:
        if (env_dir / "docker-compose.yaml").is_file() or (env_dir / "docker-compose.yml").is_file():
            unsupported.append("docker-compose environments are not supported yet")
        else:
            raise TaskFormatError("no environment/Dockerfile and no [environment].docker_image")
    if data.get("steps") or (path / "steps").is_dir():
        unsupported.append("multi-step tasks are not supported yet")
    if str(env_tbl.get("os", "linux")).lower() != "linux":
        unsupported.append("only linux task environments are supported")
    if env_tbl.get("mcp_servers"):
        unsupported.append("task MCP servers are not supported yet")

    verifier_env_tbl = verifier_tbl.get("environment") or {}
    mode = verifier_tbl.get("environment_mode")
    mode = str(mode).lower() if mode else ("separate" if verifier_env_tbl else "shared")
    if mode not in ("shared", "separate"):
        raise TaskFormatError(f"unknown [verifier].environment_mode {mode!r}")
    artifacts: list[str] = []
    for entry in data.get("artifacts") or []:
        source = entry if isinstance(entry, str) else (entry or {}).get("source")
        if isinstance(entry, dict) and entry.get("service") not in (None, "main"):
            unsupported.append("artifacts from docker-compose services are not supported yet")
        if not isinstance(source, str) or not source.startswith("/") or ".." in Path(source).parts:
            raise TaskFormatError(f"artifact source must be an absolute container path, got {source!r}")
        artifacts.append(source)
    tests_dir = path / "tests"
    verifier_dockerfile = tests_dir if mode == "separate" and (tests_dir / "Dockerfile").is_file() else None
    verifier_image = verifier_env_tbl.get("docker_image") if mode == "separate" else None
    if mode == "separate" and not artifacts:
        unsupported.append("separate verifier without [[artifacts]]: the tests would see none of the agent's work")

    memory_mb = _size_to_mb(env_tbl.get("memory_mb", env_tbl.get("memory")))
    cpus = env_tbl.get("cpus")
    agent_timeout = agent_tbl.get("timeout_sec")

    return Task(
        id=task_id,
        split=split,
        path=path,
        instruction=instruction,
        docker_image=str(docker_image) if docker_image else None,
        dockerfile_dir=dockerfile_dir,
        workdir=env_tbl.get("workdir"),
        cpus=float(cpus) if cpus is not None else None,
        memory_mb=memory_mb,
        gpus=int(env_tbl["gpus"]) if env_tbl.get("gpus") is not None else None,
        network=_network(env_tbl),
        env=resolve_env(env_tbl.get("env")),
        build_timeout_sec=float(env_tbl.get("build_timeout_sec", 600.0)),
        agent_timeout_sec=float(agent_timeout) if agent_timeout is not None else None,
        agent_user=str(agent_tbl["user"]) if agent_tbl.get("user") is not None else None,
        verifier_timeout_sec=float(verifier_tbl.get("timeout_sec", 600.0)),
        verifier_env=resolve_env(verifier_tbl.get("env")),
        verifier_user=str(verifier_tbl["user"]) if verifier_tbl.get("user") is not None else None,
        verifier_mode=mode,
        artifacts=tuple(artifacts),
        verifier_image=str(verifier_image) if verifier_image else None,
        verifier_dockerfile_dir=verifier_dockerfile,
        verifier_hash=hash_tree(tests_dir) if verifier_dockerfile else "",
        solution_env=resolve_env(solution_tbl.get("env")),
        name=name,
        category=category,
        difficulty=difficulty,
        keywords=keywords,
        metadata=dict(meta),
        content_hash=hash_tree(path),
        environment_hash=hash_tree(env_dir) if dockerfile_dir else hashlib.sha256(
            str(docker_image).encode()).hexdigest(),
        unsupported=tuple(unsupported),
    )


def load_split(split_dir: str | Path, split: str) -> tuple[list[Task], list[LoadError]]:
    """Load every task folder in a split. Bad folders are reported, not raised."""
    root = Path(split_dir).expanduser().resolve()
    if not root.is_dir():
        return [], [LoadError(root, "split directory does not exist")]
    tasks: list[Task] = []
    errors: list[LoadError] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        try:
            tasks.append(load_task(child, split))
        except TaskFormatError as exc:
            errors.append(LoadError(child, str(exc)))
    return tasks, errors
