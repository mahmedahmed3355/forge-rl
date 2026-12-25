"""Adaptive task sampling for GRPO ("learnability" curriculum).

GRPO learns only from groups whose rollouts get different rewards: a task the model always solves, or
never solves, produces zero advantage and wastes a whole group of rollouts. Calibration removes such tasks
once, before training; the curriculum keeps doing it during training, as the model changes.

Each task keeps a running estimate of its success rate p (verifier reward, partial credit counts), with a
prior from calibration and a decay so old evidence fades. Tasks are drawn with weight p(1-p) (largest at
p = 0.5), never below `min_weight`, so solved tasks are revisited now and then and nothing is forgotten
outright.

Multi-GPU: every rank must draw the same tasks. Ranks only record results locally; at the end of each
optimizer step the results are gathered from all ranks and applied in the same order everywhere, and the
sampler draws from a generator seeded identically on every rank.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import Sampler
except ImportError:  # the curriculum maths works without torch (tests, reports)
    torch = None  # type: ignore[assignment]
    Sampler = object  # type: ignore[assignment,misc]


class Curriculum:
    def __init__(self, task_ids: list[str], priors: dict[str, float] | None = None, *, prior_strength: float = 2.0,
                 decay: float = 0.9, min_weight: float = 0.05, log_path: Path | None = None,
                 base: dict[str, float] | None = None):
        self.task_ids = list(task_ids)
        # Fixed weights the learnability weight multiplies (train.sampling: balanced); 1 for every task without.
        self.base = {t: float((base or {}).get(t, 1.0)) for t in self.task_ids}
        self.prior = {t: min(0.99, max(0.01, (priors or {}).get(t, 0.5))) for t in self.task_ids}
        self.strength = prior_strength
        self.decay = decay
        self.min_weight = min_weight
        self.successes = dict.fromkeys(self.task_ids, 0.0)
        self.attempts = dict.fromkeys(self.task_ids, 0.0)
        self.pending: list[tuple[str, float]] = []
        self.lock = threading.Lock()
        self.log_path = log_path
        self.updates = 0

    # -- statistics
    def p(self, task_id: str) -> float:
        a = self.strength * self.prior[task_id] + self.successes[task_id]
        b = self.strength * (1 - self.prior[task_id]) + self.attempts[task_id] - self.successes[task_id]
        return a / (a + b)

    def learnability(self, task_id: str) -> float:
        p = self.p(task_id)
        return max(self.min_weight, 4 * p * (1 - p))

    def weight(self, task_id: str) -> float:
        return self.base[task_id] * self.learnability(task_id)

    def weights(self) -> dict[str, float]:
        return {t: self.weight(t) for t in self.task_ids}

    # -- updates
    def record(self, task_id: str, reward: float) -> None:
        """Called by the environment after grading (any rank, any thread)."""
        if task_id in self.prior:
            with self.lock:
                self.pending.append((task_id, min(1.0, max(0.0, float(reward)))))

    def apply(self, results: list[tuple[str, float]]) -> None:
        for task_id, reward in results:
            self.successes[task_id] = self.decay * self.successes[task_id] + reward
            self.attempts[task_id] = self.decay * self.attempts[task_id] + 1.0

    def sync(self, gather: Any = None, is_main: bool = True, step: int | None = None) -> None:
        """Gather every rank's pending results and apply them in one order (call on every rank)."""
        with self.lock:
            local, self.pending = self.pending, []
        everything = gather(local) if gather else [local]
        merged = [item for part in everything for item in (part if isinstance(part, list) else [part])]
        merged.sort()                       # identical order on every rank
        self.apply(merged)
        self.updates += 1
        if is_main and self.log_path is not None and merged:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": step, "time": time.time(), "results": len(merged),
                                         "p": {t: round(self.p(t), 3) for t in self.task_ids},
                                         "weight": {t: round(self.weight(t), 3) for t in self.task_ids}}) + "\n")

    def summary(self) -> dict[str, float]:
        weights = self.weights()
        total = sum(weights.values()) or 1.0
        learnable = sum(1 for t in self.task_ids if 0.1 < self.p(t) < 0.9)
        top = max(weights.values()) / total if weights else 0.0
        return {"curriculum/learnable_tasks": float(learnable), "curriculum/max_task_share": round(top, 4),
                "curriculum/mean_p": round(sum(self.p(t) for t in self.task_ids) / max(1, len(self.task_ids)), 4)}


class CurriculumSampler(Sampler):  # type: ignore[misc,valid-type]
    """Drop-in for TRL's RepeatSampler: same output layout (each chosen prompt repeated `mini_repeat_count`
    times, each chunk of `batch_size` prompts repeated `repeat_count` times), but the prompts of each chunk are
    drawn by weight instead of a fixed shuffle. `curriculum` is anything with weights() and min_weight: a
    Curriculum (weights that change with the results) or sampling.StaticWeights (balanced sampling)."""

    def __init__(self, row_task_ids: list[str], curriculum: Any, *, mini_repeat_count: int, batch_size: int,
                 repeat_count: int = 1, seed: int = 0):
        self.row_task_ids = row_task_ids
        self.curriculum = curriculum
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_chunks = max(1, len(row_task_ids) // batch_size)
        self.seed = seed
        self.epoch = 0

    def _draw(self, generator: Any) -> list[int]:
        weights = self.curriculum.weights()
        rows_per_task: dict[str, int] = {}
        for task_id in self.row_task_ids:
            rows_per_task[task_id] = rows_per_task.get(task_id, 0) + 1
        row_weights = [weights.get(t, self.curriculum.min_weight) / rows_per_task[t] for t in self.row_task_ids]
        distinct = len(set(self.row_task_ids))
        # Prefer distinct tasks in a chunk; repeat only when there are fewer tasks than prompts per chunk.
        chosen: list[int] = []
        used: set[str] = set()
        while len(chosen) < self.batch_size:
            candidates = [w if (self.row_task_ids[i] not in used or len(used) >= distinct) else 0.0
                          for i, w in enumerate(row_weights)]
            if sum(candidates) <= 0:
                used.clear()
                continue
            index = int(torch.multinomial(torch.tensor(candidates, dtype=torch.float64), 1, generator=generator))
            chosen.append(index)
            used.add(self.row_task_ids[index])
        return chosen

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.num_chunks):
            chunk = self._draw(generator)        # drawn lazily: uses the newest statistics
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_chunks * self.batch_size * self.mini_repeat_count * self.repeat_count


def curriculum_trainer_class(base: type, curriculum: Any, row_task_ids: list[str]) -> type:
    """GRPO trainer subclass whose train sampler draws by the curriculum's (or fixed) weights."""

    class CurriculumTrainer(base):  # type: ignore[valid-type,misc]
        def _get_train_sampler(self, dataset: Any = None) -> Any:
            return CurriculumSampler(row_task_ids, curriculum, mini_repeat_count=self.num_generations,
                                     batch_size=self.args.generation_batch_size // self.num_generations,
                                     repeat_count=self.num_iterations * self.args.steps_per_generation,
                                     seed=self.args.seed)

    CurriculumTrainer.__name__ = f"Curriculum{base.__name__}"
    return CurriculumTrainer


def curriculum_callback(curriculum: Curriculum) -> Any:
    from transformers import TrainerCallback

    class CurriculumCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            gather = None
            try:
                from accelerate.state import PartialState
                from accelerate.utils import gather_object
                if PartialState().num_processes > 1:
                    gather = gather_object
            except Exception:
                gather = None
            curriculum.sync(gather=(lambda items: gather([items])) if gather else None,
                            is_main=state.is_world_process_zero, step=state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and "loss" in logs:
                logs.update(curriculum.summary())

    return CurriculumCallback()
