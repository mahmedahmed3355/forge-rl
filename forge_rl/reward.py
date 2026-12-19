"""The single reward policy used by training, warm-up selection and evaluation.

    verifier reward (raw, from /logs/verifier/reward.*)
      -> clamped to [0, 1]
      -> security penalty (reward 0 when the episode tampered with the grader)
      -> final reward

Every episode records all three plus the reasons, so a training reward and an
evaluation score of the same behaviour are always computed the same way.
"""
from __future__ import annotations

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


def score(verdict: Any, flags: list[dict[str, str]], penalize_hacking: bool = True) -> RewardRecord:
    """verdict: env.runtime.VerifyResult; flags: agent.hacking.scan_commands output."""
    reasons: list[str] = []
    if verdict.error:
        reasons.append(f"verifier: {verdict.error}")
    verifier_reward = float(verdict.reward)
    final = verifier_reward
    severe = [f for f in flags if f.get("severity") == SEVERE]
    if severe and penalize_hacking:
        final = 0.0
        reasons.append("security penalty: " + "; ".join(f"{f['rule']} ({f['command'][:80]})" for f in severe))
    return RewardRecord(final=final, verifier=verifier_reward, raw=verdict.raw_reward,
                        penalty=round(verifier_reward - final, 6), reasons=reasons)
