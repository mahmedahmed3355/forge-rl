"""Docker sandbox: one throwaway container per episode.

Uses the docker CLI (no SDK dependency). Every command has a timeout enforced
both inside the container (coreutils `timeout`) and on the host. Containers are
labelled with a session id so they are always cleaned up, even after a crash
(`forge cleanup`).
"""
from __future__ import annotations

import asyncio
import atexit
import os
import shlex
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

LABEL = "forge-rl"
SESSION_LABEL = "forge-rl.session"
SESSION_ID = uuid.uuid4().hex[:12]
MAX_CAPTURE = 2_000_000  # chars kept from any single command's output


class SandboxError(RuntimeError):
    pass


# Capabilities kept by the "standard" profile: what package managers, file ownership changes and
# killing your own processes need. Dropped versus Docker's defaults: NET_RAW (raw sockets / spoofing),
# MKNOD (device nodes), SETFCAP (file capabilities), AUDIT_WRITE, SYS_CHROOT.
STANDARD_CAPS = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETGID", "SETUID", "SETPCAP",
                 "NET_BIND_SERVICE")
AGENT_UID = "1000:1000"          # the unprivileged agent user of the "strict" profile
AGENT_HOME = "/tmp/agent-home"

# Kills every process except PID 1 (docker-init), the keep-alive loop and this script.
# Run as root right before grading, so nothing the agent started can touch the verifier.
_KILL_STRAYS = r"""
keep=" 1 __KEEP__ $$ $PPID "
killed=" "
for round in 1 2 3; do
  for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    case "$keep" in *" $pid "*) continue;; esac
    case "$killed" in *" $pid "*) continue;; esac
    if [ -r "$d/stat" ] && kill -9 "$pid" 2>/dev/null; then killed="$killed$pid "; fi
  done
  sleep 0.2
done
set -- $killed
echo "$#"
"""


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False

    @property
    def output(self) -> str:
        if self.stdout and self.stderr:
            return f"{self.stdout.rstrip()}\n{self.stderr}"
        return self.stdout or self.stderr


def _clip(text: str | bytes | None) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if len(text) > MAX_CAPTURE:
        return text[: MAX_CAPTURE // 2] + "\n[... output clipped ...]\n" + text[-MAX_CAPTURE // 2:]
    return text


def _wrap_timeout(command: str, timeout: float) -> list[str]:
    seconds = max(1, int(timeout))
    inner = shlex.quote(command)
    script = (f"if command -v timeout >/dev/null 2>&1; then exec timeout -k 5 {seconds} bash -c {inner}; "
              f"else exec bash -c {inner}; fi")
    return ["bash", "-c", script]


class DockerSandbox:
    def __init__(self, image: str, *, docker_bin: str = "docker", cpus: float | None = None,
                 memory_mb: int | None = None, pids_limit: int | None = 1024, network: str = "public",
                 workdir: str | None = None, env: dict[str, str] | None = None, gpus: int | None = None,
                 user: str | None = None, name_hint: str = "task", security: str = "standard",
                 storage_mb: int | None = None):
        self.image = image
        self.docker = docker_bin
        self.cpus = cpus
        self.memory_mb = memory_mb
        self.pids_limit = pids_limit
        self.network = network
        self.workdir = workdir
        self.env = dict(env or {})
        self.gpus = gpus
        self.security = security
        self.storage_mb = storage_mb
        # strict: the agent never runs as root unless the task itself names a user.
        self.user = user or (AGENT_UID if security == "strict" else None)
        self.keep_pids: list[str] = []
        safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in name_hint.lower())[:40]
        self.name = f"forge-{safe}-{uuid.uuid4().hex[:10]}"
        self.started = False
        _registry.add(self.name)

    # ------------------------------------------------------------ commands
    def _run_argv(self) -> list[str]:
        argv = [self.docker, "run", "-d", "--name", self.name,
                "--label", LABEL, "--label", f"{SESSION_LABEL}={SESSION_ID}",
                "--entrypoint", "/bin/sh", "--init"]
        if self.network == "no-network":
            argv += ["--network", "none"]
        if self.cpus:
            argv += ["--cpus", str(self.cpus)]
        if self.memory_mb:
            argv += ["--memory", f"{int(self.memory_mb)}m"]
        if self.pids_limit:
            argv += ["--pids-limit", str(self.pids_limit)]
        if self.gpus:
            argv += ["--gpus", str(self.gpus)]
        if self.security in ("standard", "strict"):
            argv += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
            for cap in STANDARD_CAPS:
                argv += ["--cap-add", cap]
        if self.storage_mb:
            argv += ["--storage-opt", f"size={int(self.storage_mb)}m"]
        if self.workdir:
            argv += ["-w", self.workdir]
        for key, value in self.env.items():
            argv += ["-e", f"{key}={value}"]
        argv += [self.image, "-c", "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done"]
        return argv

    def _exec_argv(self, command: str, timeout: float, user: str | None, env: dict[str, str] | None,
                   workdir: str | None) -> list[str]:
        argv = [self.docker, "exec", "-i"]
        effective = user or self.user
        if effective:
            argv += ["-u", str(effective)]
        if effective and effective not in ("root", "0") and self.security == "strict":
            argv += ["-e", f"HOME={AGENT_HOME}"]
        if workdir:
            argv += ["-w", workdir]
        for key, value in (env or {}).items():
            argv += ["-e", f"{key}={value}"]
        return [*argv, self.name, *_wrap_timeout(command, timeout)]

    _SETUP = "mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 777 /logs /logs/agent /logs/verifier"

    def _setup_command(self) -> str:
        """Log dirs, plus (strict) a writable home and working directory for the agent user."""
        steps = [self._SETUP]
        if self.security == "strict" and self.user and self.user not in ("root", "0"):
            owner = shlex.quote(self.user)
            steps.append(f"mkdir -p {AGENT_HOME} && chown {owner} {AGENT_HOME} && chown -R {owner} \"$(pwd)\"")
        return " && ".join(steps) + " && { cat /proc/1/task/1/children 2>/dev/null || true; }"

    def _after_setup(self, result: ExecResult) -> None:
        if result.exit_code != 0:
            raise SandboxError(f"container setup failed: {result.output[-2000:]}")
        self.keep_pids = [p for p in result.stdout.split() if p.isdigit()]

    def _kill_strays_command(self) -> str:
        return _KILL_STRAYS.replace("__KEEP__", " ".join(self.keep_pids))

    # ---------------------------------------------------------------- sync
    def start(self, timeout: float = 120) -> None:
        proc = subprocess.run(self._run_argv(), capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise SandboxError(f"docker run failed: {proc.stderr.strip()[-2000:]}")
        self.started = True
        self._after_setup(self.exec(self._setup_command(), timeout=300, user="root"))

    def kill_strays(self) -> int:
        """Kill every process the agent left behind; returns how many were killed."""
        result = self.exec(self._kill_strays_command(), timeout=60, user="root")
        last = result.stdout.strip().splitlines()[-1:] if result.stdout.strip() else []
        return int(last[0]) if last and last[0].isdigit() else 0

    def exec(self, command: str, timeout: float = 120, user: str | None = None,
             env: dict[str, str] | None = None, workdir: str | None = None) -> ExecResult:
        if not self.started:
            raise SandboxError("sandbox is not started")
        argv = self._exec_argv(command, timeout, user, env, workdir)
        started = time.monotonic()
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=timeout + 20, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(124, _clip(exc.stdout), _clip(exc.stderr), time.monotonic() - started, True)
        code = proc.returncode
        return ExecResult(code, _clip(proc.stdout), _clip(proc.stderr), time.monotonic() - started, code == 124)

    def copy_in(self, local_dir: Path, remote_dir: str, timeout: float = 300) -> None:
        mk = self.exec(f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)}",
                       timeout=60, user="root")
        if mk.exit_code != 0:
            raise SandboxError(f"cannot create {remote_dir}: {mk.output[-500:]}")
        proc = subprocess.run([self.docker, "cp", f"{local_dir}/.", f"{self.name}:{remote_dir}"],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise SandboxError(f"docker cp failed: {proc.stderr.strip()[-1000:]}")
        self.exec(f"chmod -R a+rX {shlex.quote(remote_dir)}", timeout=60, user="root")

    def copy_out(self, remote_path: str, local_dir: Path, timeout: float = 300) -> Path | None:
        """Copy a file or directory out of the container into local_dir; None if it does not exist."""
        local_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([self.docker, "cp", f"{self.name}:{remote_path}", str(local_dir)],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            if "No such container:path" in proc.stderr or "Could not find the file" in proc.stderr:
                return None
            raise SandboxError(f"docker cp out failed: {proc.stderr.strip()[-500:]}")
        return local_dir / Path(remote_path).name

    def copy_path_in(self, local_path: Path, remote_path: str, timeout: float = 300) -> None:
        """Copy one file or directory to exactly `remote_path` (parents are created)."""
        parent = str(Path(remote_path).parent)
        self.exec(f"mkdir -p {shlex.quote(parent)} && rm -rf {shlex.quote(remote_path)}", timeout=60, user="root")
        proc = subprocess.run([self.docker, "cp", str(local_path), f"{self.name}:{remote_path}"],
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise SandboxError(f"docker cp in failed: {proc.stderr.strip()[-500:]}")

    def read_file(self, remote_path: str, timeout: float = 60) -> str | None:
        quoted = shlex.quote(remote_path)
        result = self.exec(f"if [ -f {quoted} ]; then cat {quoted}; else exit 3; fi",
                           timeout=timeout, user="root")
        if result.exit_code == 3:
            return None
        if result.exit_code != 0:
            raise SandboxError(f"cannot read {remote_path}: {result.stderr[-500:]}")
        return result.stdout

    def stop(self) -> None:
        subprocess.run([self.docker, "rm", "-f", "-v", self.name], capture_output=True, timeout=120)
        self.started = False
        _registry.discard(self.name)

    def stop_in_background(self) -> None:
        try:
            subprocess.Popen([self.docker, "rm", "-f", "-v", self.name], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            pass
        self.started = False
        _registry.discard(self.name)

    # --------------------------------------------------------------- async
    async def _arun(self, argv: list[str], timeout: float) -> tuple[int, str, str, bool]:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()
            return 124, _clip(out), _clip(err), True
        return proc.returncode or 0, _clip(out), _clip(err), False

    async def astart(self, timeout: float = 120) -> None:
        code, _, err, _ = await self._arun(self._run_argv(), timeout)
        if code != 0:
            raise SandboxError(f"docker run failed: {err.strip()[-2000:]}")
        self.started = True
        self._after_setup(await self.aexec(self._setup_command(), timeout=300, user="root"))

    async def akill_strays(self) -> int:
        result = await self.aexec(self._kill_strays_command(), timeout=60, user="root")
        last = result.stdout.strip().splitlines()[-1:] if result.stdout.strip() else []
        return int(last[0]) if last and last[0].isdigit() else 0

    async def aexec(self, command: str, timeout: float = 120, user: str | None = None,
                    env: dict[str, str] | None = None, workdir: str | None = None) -> ExecResult:
        if not self.started:
            raise SandboxError("sandbox is not started")
        started = time.monotonic()
        code, out, err, host_timeout = await self._arun(
            self._exec_argv(command, timeout, user, env, workdir), timeout + 20)
        return ExecResult(code, out, err, time.monotonic() - started, host_timeout or code == 124)

    async def astop(self) -> None:
        await self._arun([self.docker, "rm", "-f", "-v", self.name], 120)
        self.started = False
        _registry.discard(self.name)


# ------------------------------------------------------------------ images
class ImageCache:
    """Builds (or pulls) each task image once; safe to call from many threads."""

    def __init__(self, docker_bin: str = "docker"):
        self.docker = docker_bin
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._ready: set[str] = set()

    def _lock(self, tag: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(tag, threading.Lock())

    def exists(self, tag: str) -> bool:
        proc = subprocess.run([self.docker, "image", "inspect", tag], capture_output=True, timeout=60)
        return proc.returncode == 0

    def ensure(self, task) -> str:  # task: forge_rl.tasks.model.Task
        tag = task.image_tag
        if tag in self._ready:
            return tag
        with self._lock(tag):
            if tag in self._ready:
                return tag
            if not self.exists(tag):
                if task.dockerfile_dir is not None:
                    self._build(task.dockerfile_dir, tag, task.build_timeout_sec)
                else:
                    self._pull(tag, task.build_timeout_sec)
            self._ready.add(tag)
        return tag

    def ensure_verifier(self, task) -> str:
        """Image for a separate verifier container (built from tests/Dockerfile, pulled, or the task image)."""
        tag = task.verifier_image_tag
        if task.verifier_dockerfile_dir is None and not task.verifier_image:
            return self.ensure(task)
        if tag in self._ready:
            return tag
        with self._lock(tag):
            if tag not in self._ready:
                if not self.exists(tag):
                    if task.verifier_dockerfile_dir is not None:
                        self._build(task.verifier_dockerfile_dir, tag, task.build_timeout_sec)
                    else:
                        self._pull(tag, task.build_timeout_sec)
                self._ready.add(tag)
        return tag

    def _build(self, context: Path, tag: str, timeout: float) -> None:
        try:
            proc = subprocess.run([self.docker, "build", "-t", tag, "--label", LABEL, str(context)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"image build timed out after {int(timeout)}s") from exc
        if proc.returncode != 0:
            raise SandboxError("image build failed:\n" + (proc.stderr or proc.stdout)[-3000:])

    def _pull(self, image: str, timeout: float) -> None:
        try:
            proc = subprocess.run([self.docker, "pull", image], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"image pull timed out after {int(timeout)}s") from exc
        if proc.returncode != 0:
            raise SandboxError(f"image pull failed: {proc.stderr.strip()[-2000:]}")


# ----------------------------------------------------------------- cleanup
class _Registry:
    def __init__(self):
        self.names: set[str] = set()
        self.lock = threading.Lock()

    def add(self, name: str) -> None:
        with self.lock:
            self.names.add(name)

    def discard(self, name: str) -> None:
        with self.lock:
            self.names.discard(name)


_registry = _Registry()


def cleanup_session(docker_bin: str = "docker") -> None:
    with _registry.lock:
        names = list(_registry.names)
        _registry.names.clear()
    if not names:
        return
    try:
        subprocess.run([docker_bin, "rm", "-f", "-v", *names], capture_output=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        pass


def cleanup_all(docker_bin: str = "docker") -> int:
    """Remove every container created by forge-rl on this machine."""
    proc = subprocess.run([docker_bin, "ps", "-aq", "--filter", f"label={LABEL}"],
                          capture_output=True, text=True, timeout=60)
    ids = proc.stdout.split()
    if ids:
        subprocess.run([docker_bin, "rm", "-f", "-v", *ids], capture_output=True, timeout=600)
    return len(ids)


def docker_available(docker_bin: str = "docker") -> tuple[bool, str]:
    try:
        proc = subprocess.run([docker_bin, "info", "--format", "{{.ServerVersion}}"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, proc.stderr.strip()[-300:]
    return True, proc.stdout.strip()


atexit.register(lambda: cleanup_session(os.environ.get("FORGE_DOCKER_BIN", "docker")))
