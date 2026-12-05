"""Does the teacher's model predict the learner? (roadmap step 3)

Each training result is predicted before anything learns from it, by the
factored teacher's model and by two running averages, and every predictor is
scored by log loss. The averages are the bar the model has to clear:

- ``task_average``: a running average per task, what per-task weighting
  knows.
- ``cell_average``: a running average per cell. With enough results per
  cell this is hard to beat, so ``advantage`` is measured against it.

``prior`` is the factored part alone, without the cells' own records: it
says whether the low-rank structure predicts anything, which is what a cell
with no results yet relies on.

Online, a consumer hands reports to ``Calibration.observe_reports`` before
``Stream.report``. Offline, ``replay`` runs the same test over a log of
reports (one JSON object per line, in the order they arrived).
"""

from __future__ import annotations

import json
import math
from typing import Iterable, Mapping

from odtrta.document import Cell, DocId
from odtrta.space import CellSpace, task_key
from odtrta.teacher import Outcome, Teacher, make

DECAY = 0.999  # per result, for the running log losses
BASELINE_DECAY = 0.99  # per result on a task or cell, for the running averages
PREDICTORS = ("factored", "prior", "task_average", "cell_average")


def _log_loss(p: float, y: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


class Calibration:
    """``model`` is the factored teacher steering the stream, which the
    stream itself updates; without one, a shadow factored model is kept here
    and updated after each prediction."""

    def __init__(self, space: CellSpace, model: Teacher | None = None, seed: int = 0):
        self.space = space
        if model is not None and model.name == "factored":
            self.model, self.shadow = model, False
        else:
            self.model, self.shadow = make("factored", space, seed), True
        self.task: dict[str, list[float]] = {}  # task -> [decayed hits, decayed count]
        self.cell: dict[str, list[float]] = {}  # cell key -> [decayed hits, decayed count]
        self.loss = {name: 0.0 for name in PREDICTORS} | {"count": 0.0}
        self.total = {name: 0.0 for name in PREDICTORS} | {"count": 0.0}  # undecayed

    def observe_reports(self, reports: Iterable[Mapping]) -> None:
        for r in reports:
            if "correct" not in r or "id" not in r:
                continue
            try:
                parsed = DocId.parse(r["id"])
            except ValueError:
                continue
            cell = parsed.cell
            if self.space.versions.get(cell.domain) != parsed.version or not self.space.is_train(cell):
                continue
            self.observe(cell, Outcome.from_report(r))

    def observe(self, cell: Cell, outcome: Outcome) -> None:
        if outcome.correct is None:
            return
        y = outcome.correct
        t, k = task_key(cell), cell.key()
        th, tn = self.task.get(t, (0.0, 0.0))
        ch, cn = self.cell.get(k, (0.0, 0.0))
        predictions = {
            "factored": self.model.predict(cell),
            "prior": self.model.predict_factored(cell),
            "task_average": (th + 0.5) / (tn + 1.0),
            "cell_average": (ch + 0.5) / (cn + 1.0),
        }
        for name, p in predictions.items():
            ll = _log_loss(p, y)
            self.loss[name] = self.loss[name] * DECAY + ll
            self.total[name] += ll
        self.loss["count"] = self.loss["count"] * DECAY + 1.0
        self.total["count"] += 1.0
        self.task[t] = [th * BASELINE_DECAY + y, tn * BASELINE_DECAY + 1.0]
        self.cell[k] = [ch * BASELINE_DECAY + y, cn * BASELINE_DECAY + 1.0]
        if self.shadow:
            self.model.observe(cell, outcome)

    def metrics(self) -> dict[str, float]:
        """Recent mean log loss per predictor (fading per result), and the
        model's advantage over each running average: above zero, it
        predicts the learner better than counting does."""
        n = self.loss["count"]
        if n <= 0:
            return {}
        out = {f"calibration/{name}": self.loss[name] / n for name in PREDICTORS}
        out["calibration/advantage"] = out["calibration/cell_average"] - out["calibration/factored"]
        out["calibration/advantage_task"] = out["calibration/task_average"] - out["calibration/factored"]
        return out

    def summary(self) -> dict[str, float]:
        """Mean log loss per predictor over everything observed."""
        n = self.total["count"]
        out = {name: self.total[name] / n for name in PREDICTORS} if n else {}
        out["count"] = n
        return out

    def state_dict(self) -> dict:
        out = {"task": self.task, "cell": self.cell, "loss": self.loss, "total": self.total}
        if self.shadow:
            out["model"] = self.model.state_dict()
        return out

    def load_state_dict(self, state: Mapping) -> None:
        self.task = {k: list(v) for k, v in (state.get("task") or {}).items()}
        self.cell = {k: list(v) for k, v in (state.get("cell") or {}).items()}
        for name in ("loss", "total"):
            saved = state.get(name) or {}
            # A state from before a predictor existed starts the tallies over,
            # rather than reading the missing one as zero loss.
            if all(k in saved for k in getattr(self, name)):
                getattr(self, name).update(saved)
        if self.shadow and state.get("model"):
            self.model.load_state_dict(state["model"])


def replay(lines: Iterable[str], start_step: int = 0, seed: int = 0) -> dict[str, float]:
    """The step 3 test over a log of training reports. Everything trains the
    model; only results from ``start_step`` on are scored, so a run can be
    judged once the early chaos is over. Reports without a ``step`` count
    as step 0."""
    space = CellSpace()
    cal = Calibration(space, seed=seed)
    started = False
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split", "train") != "train":
            continue
        if not started and r.get("step", 0) >= start_step:
            started = True
            cal.total = {name: 0.0 for name in PREDICTORS} | {"count": 0.0}
        cal.observe_reports([r])
    return cal.summary() if started else {"count": 0.0}
