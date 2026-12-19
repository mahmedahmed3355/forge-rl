"""Reward shaping: small, bounded nudges on top of the verifier's reward.

Keep shaping small next to the task reward; a large bonus for anything other than solving the task
teaches the model to chase the bonus. forge-rl clamps the total to [0, 1] and still zeroes the reward
of an episode that tampers with the grader.
"""
from __future__ import annotations


def fewer_turns(task, verdict, commands):
    """Up to -0.1 for solved episodes that needed many tool calls; no opinion on failed ones."""
    if verdict.reward < 1.0:
        return None
    extra = max(0, len(commands) - 5)
    return -min(0.1, 0.01 * extra)
