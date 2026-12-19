"""The single reward policy used by training, warm-up selection and evaluation.

    verifier reward (raw, from /logs/verifier/reward.*)
      -> clamped to [0, 1]
      -> + reward shaping plugins (optional, e.g. a bonus for fewer turns), clamped to [0, 1]
      -> security penalty (reward 0 when the episode tampered with the grader)
      -> final reward

A shaping plugin is any function `(task, verdict, commands) -> float | None` referenced in
`reward.shaping` ("module:function"). It returns a delta; None means "no opinion". Example:

    def fewer_turns(task, verdict, commands):
        if verdict.reward >= 1.0:
            return 0.1 * max(0, 10 - len(commands)) / 10   # up to +0.1 for solving quickly
        return None

Every episode records all three plus the reasons, so a training reward and an
evaluation score of the same behaviour are always computed the same way.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from .agent.hacking import SEVERE


@dataclass
class RewardRecord:
    final: float                       # what GRPO optimises and evaluation counts
    verifier: float                    # verifier reward clamped to [0, 1]
    raw: float | None                  # exactly what the verifier wrote (None: nothing usable)
    penalty: float = 0.0               # verifier - final
    reasons: list[str] = field(default_factory=list)

    @property
    def penalized(self) -> bool:
        return self.penalty > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_shaping(specs: list[str]) -> list[tuple[str, Callable[..., Any]]]:
    from .plugins import load_object
    loaded = []
    for spec in specs:
        fn = load_object(spec, "forge_rl.rewards")
        if not callable(fn):
            raise TypeError(f"reward shaping {spec!r} is not callable")
        loaded.append((spec, fn))
    return loaded


def shaping_deltas(shaping: list[tuple[str, Callable[..., Any]]], task: Any, verdict: Any,
                   commands: list[str]) -> list[tuple[str, float]]:
    deltas = []
    for name, fn in shaping:
        try:
            value = fn(task, verdict, list(commands))
        except Exception as exc:  # a broken plugin must not crash training; it is reported instead
            deltas.append((f"{name} failed: {type(exc).__name__}: {exc}", 0.0))
            continue
        if value is not None:
            deltas.append((name, float(value)))
    return deltas


def score(verdict: Any, flags: list[dict[str, str]], penalize_hacking: bool = True,
          deltas: list[tuple[str, float]] | None = None) -> RewardRecord:
    """verdict: env.runtime.VerifyResult; flags: agent.hacking.scan_commands output;
    deltas: shaping_deltas(...) output."""
    reasons: list[str] = []
    if verdict.error:
        reasons.append(f"verifier: {verdict.error}")
    verifier_reward = float(verdict.reward)
    final = verifier_reward
    for name, delta in deltas or []:
        reasons.append(f"shaping {name}: {delta:+.3f}")
        final += delta
    final = min(1.0, max(0.0, final))
    severe = [f for f in flags if f.get("severity") == SEVERE]
    if severe and penalize_hacking:
        final = 0.0
        reasons.append("security penalty: " + "; ".join(f"{f['rule']} ({f['command'][:80]})" for f in severe))
    return RewardRecord(final=final, verifier=verifier_reward, raw=verdict.raw_reward,
                        penalty=round(max(0.0, verifier_reward - final), 6) if severe and penalize_hacking else 0.0,
                        reasons=reasons)
