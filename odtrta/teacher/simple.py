"""The baselines the factored teacher has to beat (``next/teacher.md``).

Each is the correct version of a simple method, not a copy of any
trainer's implementation:

- ``fixed`` - every training cell equally often.
- ``loss`` - tasks weighted by their answer-span loss (not a whole row's
  loss), standardized across tasks so no temperature needs tuning.
- ``progress`` - tasks weighted by absolute learning progress, the gap
  between a fast and a slow moving average of each task's score (the
  Teacher-Student Curriculum Learning bandit).

Both per-task teachers sample uniformly among a task's cells, so all
difficulties, views and framings equally.
"""

from __future__ import annotations

import math
from collections import defaultdict

from odtrta.document import Cell
from odtrta.space import CellSpace, task_key
from odtrta.teacher.base import Outcome, Teacher

FLOOR = 0.1  # share of every batch spread evenly over all tasks


class FixedTeacher(Teacher):
    name = "fixed"

    def choose(self, n: int) -> list[Cell]:
        cells = self.space.train
        return self._draw(cells, [1.0] * len(cells), n, self._rng())


class _PerTask(Teacher):
    def __init__(self, space: CellSpace, seed: int = 0):
        super().__init__(space, seed)
        self.by_task: dict[str, list[Cell]] = defaultdict(list)
        for c in space.train:
            self.by_task[task_key(c)].append(c)
        self.task_names = sorted(self.by_task)

    def task_weights(self) -> list[float]:
        raise NotImplementedError

    def choose(self, n: int) -> list[Cell]:
        raw = self.task_weights()
        total = sum(raw) or 1.0
        k = len(raw)
        mix = [(1 - FLOOR) * w / total + FLOOR / k for w in raw]
        cells, weights = [], []
        for name, w in zip(self.task_names, mix):
            group = self.by_task[name]
            for c in group:
                cells.append(c)
                weights.append(w / len(group))
        return self._draw(cells, weights, n, self._rng())


class LossTeacher(_PerTask):
    name = "loss"
    ALPHA = 0.05

    def __init__(self, space: CellSpace, seed: int = 0):
        super().__init__(space, seed)
        self.ema: dict[str, float] = {}

    def observe(self, cell: Cell, outcome: Outcome) -> None:
        super().observe(cell, outcome)
        if outcome.loss is None:
            return
        k = task_key(cell)
        prev = self.ema.get(k)
        self.ema[k] = outcome.loss if prev is None else prev + self.ALPHA * (outcome.loss - prev)

    def task_weights(self) -> list[float]:
        if not self.ema:
            return [1.0] * len(self.task_names)
        top = max(self.ema.values())
        vals = [self.ema.get(t, top) for t in self.task_names]  # unseen: as hard as the hardest
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        if std == 0:
            return [1.0] * len(vals)
        return [math.exp((v - mean) / std) for v in vals]

    def state_dict(self) -> dict:
        return {**super().state_dict(), "ema": dict(self.ema)}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.ema = dict(state["ema"])


class ProgressTeacher(_PerTask):
    name = "progress"
    FAST, SLOW = 0.1, 0.01
    WARMUP = 20  # results per task before its progress estimate is trusted

    def __init__(self, space: CellSpace, seed: int = 0):
        super().__init__(space, seed)
        self.fast: dict[str, float] = {}
        self.slow: dict[str, float] = {}
        self.count: dict[str, int] = defaultdict(int)

    def observe(self, cell: Cell, outcome: Outcome) -> None:
        super().observe(cell, outcome)
        y = outcome.score
        if y is None:
            return
        k = task_key(cell)
        self.count[k] += 1
        if k not in self.fast:
            self.fast[k] = self.slow[k] = y
        else:
            self.fast[k] += self.FAST * (y - self.fast[k])
            self.slow[k] += self.SLOW * (y - self.slow[k])

    def task_weights(self) -> list[float]:
        lp = {t: abs(self.fast[t] - self.slow[t]) for t in self.fast}
        top = max(lp.values(), default=0.0) or 1.0
        return [
            lp[t] if self.count[t] >= self.WARMUP else top  # optimistic until warmed up
            for t in self.task_names
        ]

    def state_dict(self) -> dict:
        return {**super().state_dict(), "fast": dict(self.fast), "slow": dict(self.slow), "count": dict(self.count)}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.fast = dict(state["fast"])
        self.slow = dict(state["slow"])
        self.count = defaultdict(int, state["count"])
