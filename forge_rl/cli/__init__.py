"""`forge` command line.

Each module holds one group of commands and only parses options and prints; the work is in
`forge_rl.services` and the library modules. Commands are registered here so `forge --help` lists them
in workflow order.
"""
from __future__ import annotations

import typer

from .. import __version__
from . import agent, experiment, project, runs, tasks, traj
from ._common import console

__all__ = ["app", "console", "main"]

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="forge-rl: train terminal agents with reinforcement learning on your own tasks.")


def _show_version(value: bool) -> None:
    if value:
        print(f"forge-rl {__version__}")
        raise typer.Exit()


@app.callback()
def _main(version: bool = typer.Option(False, "--version", callback=_show_version, is_eager=True,
                                       help="Show the version and exit.")) -> None:
    """forge-rl: train terminal agents with reinforcement learning on your own tasks."""


for name, fn in (("init", project.init), ("doctor", project.doctor), ("check-model", project.check_model_cmd),
                 ("validate", tasks.validate), ("eval", agent.eval_cmd), ("run", runs.run),
                 ("resume", runs.resume), ("status", runs.status), ("report", runs.report),
                 ("compare", runs.compare), ("export", runs.export), ("cleanup", project.cleanup),
                 ("audit", tasks.audit), ("failures", runs.failures), ("collect", agent.collect),
                 ("import", agent.import_cmd)):
    app.command(name)(fn)
app.add_typer(agent.learn_app, name="learn")
app.command("try")(agent.try_cmd)
app.command("serve")(agent.serve)
app.command("serve-mcp")(agent.serve_mcp)
app.add_typer(tasks.tasks_app, name="tasks")
app.add_typer(traj.traj_app, name="traj")
app.add_typer(experiment.experiment_app, name="experiment")
app.command("version")(project.version)


def _exit_on_sigterm() -> None:
    """SIGTERM (docker stop, a cloud VM shutting down, `kill`) unwinds like Ctrl-C, so `finally` blocks and
    atexit handlers remove every container this process started."""
    import signal

    def handler(signum, frame):
        raise SystemExit(128 + signum)
    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not in the main thread
        pass


def main() -> None:
    _exit_on_sigterm()
    app()


if __name__ == "__main__":
    main()
