"""Subprocess entry point: `python -m forge_rl.stages --project DIR --run NAME stage [stage ...]`.

`forge run` starts GPU-heavy stages through this module so each one gets a
fresh process (and fresh GPU memory). Multi-GPU training is launched with
`accelerate launch -m forge_rl.stages ...`.
"""
from __future__ import annotations

import argparse
import sys

from .pipeline import STAGES, Context, Run, StageError, run_stages_in_process


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forge_rl.stages")
    parser.add_argument("--project", default=".")
    parser.add_argument("--run", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("stages", nargs="+", choices=STAGES)
    args = parser.parse_args(argv)
    from .cli import _exit_on_sigterm
    _exit_on_sigterm()
    try:
        run = Run.open(args.project, args.run)
        run_stages_in_process(run, args.stages, Context(), force=args.force)
    except StageError as exc:
        print(f"[forge] error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
