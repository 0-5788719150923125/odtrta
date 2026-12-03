"""What every teacher shares: choosing cells, observing outcomes, and its own
reproducible randomness (odtrta's RNG, keyed by the run's seed)."""

from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from odtrta.document import Cell
from odtrta.rng import Rng, derive
from odtrta.space import CellSpace


@dataclass
class Outcome:
    """One result, reduced to what teachers read.

    ``correct`` is exact match (1.0 or 0.0). ``soft`` is the probability the
    learner gave the whole answer under teacher forcing, exp(-total answer
    loss): it says how close a wrong answer was. ``loss`` is the mean
    per-token answer loss. Any of them may be missing.
    """

    correct: float | None = None
    soft: float | None = None
    loss: float | None = None

    @property
    def score(self) -> float | None:
        """The single best summary: exact match if known, else soft."""
        if self.correct is not None:
            return self.correct
        return self.soft

    @classmethod
    def from_report(cls, report: Mapping) -> "Outcome":
        correct = report.get("correct")
        losses = report.get("loss") or {}
        tokens = report.get("tokens") or {}
        loss = losses.get("answer")
        n = tokens.get("answer")
        soft = None
        if loss is not None:
            total = loss * (n if n else 1)
            soft = math.exp(-min(total, 50.0))
        return cls(
            correct=None if correct is None else float(bool(correct)),
            soft=soft,
            loss=None if loss is None else float(loss),
        )


class Teacher:
    name = ""

    def __init__(self, space: CellSpace, seed: int = 0):
        self.space = space
        self.seed = seed
        self._draws = 0
        self.last_choice: Counter = Counter()
        self.observed = 0

    def _rng(self) -> Rng:
        self._draws += 1
        return Rng(derive("teacher", self.name, self.seed, self._draws))

    def choose(self, n: int) -> list[Cell]:
        raise NotImplementedError

    def observe(self, cell: Cell, outcome: Outcome) -> None:
        self.observed += 1

    def predict(self, cell: Cell) -> float | None:
        """Predicted chance of an exact answer, if the teacher has a model."""
        return None

    def metrics(self) -> dict[str, float]:
        total = sum(self.last_choice.values()) or 1
        out = {f"teacher/share/{k}": v / total for k, v in sorted(self.last_choice.items())}
        out["teacher/observed"] = float(self.observed)
        return out

    def state_dict(self) -> dict:
        return {"name": self.name, "seed": self.seed, "draws": self._draws, "observed": self.observed}

    def load_state_dict(self, state: dict) -> None:
        if state.get("name") != self.name:
            raise ValueError(f"state is for teacher {state.get('name')!r}, not {self.name!r}")
        self.seed = state["seed"]
        self._draws = state["draws"]
        self.observed = state.get("observed", 0)

    def _draw(self, cells: Sequence[Cell], weights: Sequence[float], n: int, rng: Rng) -> list[Cell]:
        cum = []
        acc = 0.0
        for w in weights:
            acc += w
            cum.append(acc)
        if acc <= 0:
            raise ValueError("teacher weights sum to zero")
        out = []
        for _ in range(n):
            i = bisect.bisect_right(cum, rng.random() * acc)
            out.append(cells[min(i, len(cells) - 1)])
        from odtrta.space import task_key

        self.last_choice = Counter(task_key(c) for c in out)
        return out
