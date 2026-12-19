"""Capture every GRPO rollout into the trajectory store.

TRL's GRPOTrainer generates a batch, scores it with our TerminalEnv and computes
advantages inside `_generate_and_score_completions`. A thin subclass records, for
each rollout: the full conversation (prompt + every assistant and tool message),
the completion token ids, TRL's tool mask (1 = model token, 0 = tool output), the
sampling log-probabilities when TRL computed them (vLLM generation), the group
advantage, the training step and the reward breakdown from the environment.

The hooks rely on TRL internals (`_generate`'s return layout, `self.environments`),
so every step is defensive: if the layout is not what we expect, capture is turned
off with one warning and training continues untouched.
"""
from __future__ import annotations

from typing import Any

from .store import TrajectoryRecord, TrajectoryStore

EXPECTED_GENERATE_FIELDS = 9   # TRL 1.20: prompt_ids, completion_ids, tool_mask, completions, logps, ...


def _plain(value: Any) -> Any:
    """Tensors / numpy -> Python lists or floats."""
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _messages(completion: Any) -> list[dict[str, Any]] | None:
    if not isinstance(completion, list):
        return None
    out = []
    for message in completion:
        if not isinstance(message, dict):
            return None
        item = {k: v for k, v in message.items() if k in ("role", "content", "tool_calls", "name")}
        if not isinstance(item.get("content"), (str, type(None))):
            item["content"] = str(item.get("content"))
        out.append(item)
    return out


def build_records(trainer: Any, inputs: list[dict[str, Any]], output: dict[str, Any], generated: tuple,
                  run: str, store_prompt_ids: bool) -> list[TrajectoryRecord]:
    prompts, result = generated
    if not isinstance(result, tuple) or len(result) < 5:
        raise ValueError(f"unexpected _generate result layout ({type(result).__name__})")
    prompt_ids, completion_ids, tool_masks, completions, logps = result[:5]
    environments = getattr(trainer, "environments", None) or []
    advantages = _plain(output.get("advantages"))
    step = int(getattr(trainer.state, "global_step", 0))
    records = []
    for i, example in enumerate(inputs):
        env = environments[i] if i < len(environments) else None
        info = getattr(env, "last_record", None) or {}
        task, score = info.get("task"), info.get("record")
        if task is None or score is None:
            continue
        prompt = prompts[i] if isinstance(prompts[i], list) else []
        completion = _messages(completions[i]) if completions is not None else None
        messages = [dict(m) for m in prompt] + completion if completion is not None else None
        records.append(TrajectoryRecord(
            task_id=task.id, task_hash=task.content_hash, split=task.split, source="grpo", run=run,
            reward=score.final, success=score.final >= 1.0 - 1e-9, category=task.category,
            policy=f"grpo:{run}", policy_step=step, group_key=f"{run}:grpo:{step}:{task.id}",
            verifier_reward=score.verifier, raw_reward=score.raw, penalty=score.penalty,
            reward_reasons=list(score.reasons), flags=list(info.get("flags") or []),
            termination="done", turns=len(info.get("commands") or []), commands=list(info.get("commands") or []),
            messages=messages,
            prompt_ids=_plain(prompt_ids[i]) if store_prompt_ids and prompt_ids is not None else None,
            completion_ids=_plain(completion_ids[i]) if completion_ids is not None else None,
            tool_mask=_plain(tool_masks[i]) if tool_masks is not None else None,
            logprobs=_plain(logps[i]) if logps is not None else None,
            advantage=float(advantages[i]) if isinstance(advantages, list) and i < len(advantages) else None,
            meta={"prompt_length": len(_plain(prompt_ids[i]) or []) if prompt_ids is not None else None,
                  "example_task_id": example.get("task_id")}))
    return records


def capturing_trainer_class(base: type, store: TrajectoryStore, run: str, store_prompt_ids: bool = False,
                            log=print) -> type:
    """A GRPOTrainer subclass that records every rollout into `store`."""

    class CapturingGRPOTrainer(base):  # type: ignore[valid-type, misc]
        _forge_capture_on = True
        _forge_generated: tuple[Any, Any] | None = None

        def _generate(self, prompts, *args, **kwargs):
            result = super()._generate(prompts, *args, **kwargs)
            self._forge_generated = (prompts, result)
            return result

        def _generate_and_score_completions(self, inputs):
            output = super()._generate_and_score_completions(inputs)
            generated = self._forge_generated
            if self._forge_capture_on and generated is not None:
                try:
                    records = build_records(self, inputs, output, generated, run, store_prompt_ids)
                    store.add(records)
                except Exception as exc:  # never let bookkeeping break training
                    self._forge_capture_on = False
                    log(f"[forge] GRPO trajectory capture disabled: {type(exc).__name__}: {exc}")
                finally:
                    self._forge_generated = None
            return output

    return CapturingGRPOTrainer
