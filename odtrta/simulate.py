"""A simulated learner, for testing teachers without a GPU (roadmap step 2).

The learner has a few hidden skills. Each task leans on some of them; each
difficulty level costs more skill; views and framing features cost a
little; every (task, framing) pair has a small quirk the factored model
can't represent; and framings the learner has seen often get easier
(memorizing the phrasing).

One interaction is there because a real learner showed it: when a tool
computes the answer, difficulty hardly matters (the learner copies the
result), so the tool framing pays a fraction of each level's cost. The
factored model's difficulty term can't vary by framing; the cells' own
records have to catch it. Held-out framings never get that bonus, which is
what the framing gap measures.

Practice raises a skill in proportion to sigmoid'(margin): most at the
frontier, almost nothing on cells far too easy or far too hard. That is
the zone-of-proximal-development assumption, and it is built in, so a win
here shows the machinery works, not that the hypothesis holds. The Praxis
run tests the hypothesis (``next/roadmap.md``).

Arithmetic tasks get a fixed profile (comparison learns fast; addition,
subtraction and sums share a slower skill; long multiplication, division,
roots and powers need a skill that tops out after two digits); other tasks
get random ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from odtrta.document import Cell
from odtrta.framing import FRAMINGS
from odtrta.rng import Rng, derive
from odtrta.space import CellSpace, task_key
from odtrta.teacher import Outcome, Teacher, make


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class TaskProfile:
    loading: tuple[float, ...]  # weight on each hidden skill
    offset: float  # margin lost before any difficulty
    slope: float  # margin lost per difficulty level
    rate: float  # how fast practice moves the skills


# Share of each difficulty level's cost a framing base pays (1 if absent).
LEVEL_COST = {"tool": 0.15}

SKILLS = 3
CEILINGS = (8.0, 10.0, 3.0)  # skill 2 tops out: long multiplication stays out of reach

ARITHMETIC = {
    "arithmetic.max": TaskProfile((1.0, 0.0, 0.0), -1.0, 0.35, 0.10),
    "arithmetic.add": TaskProfile((0.2, 0.9, 0.0), 0.0, 0.85, 0.05),
    "arithmetic.sub": TaskProfile((0.3, 0.8, 0.0), 0.5, 0.95, 0.05),
    "arithmetic.next": TaskProfile((0.5, 0.6, 0.0), 0.5, 0.75, 0.04),
    "arithmetic.mul": TaskProfile((0.0, 0.2, 1.0), 1.0, 1.40, 0.05),
    "arithmetic.sum": TaskProfile((0.2, 0.9, 0.0), 0.5, 0.95, 0.04),
    "arithmetic.div": TaskProfile((0.0, 0.3, 1.0), 1.0, 1.40, 0.05),
    "arithmetic.sqrt": TaskProfile((0.0, 0.2, 1.0), 1.2, 1.50, 0.04),
    "arithmetic.pow": TaskProfile((0.0, 0.2, 1.0), 1.0, 1.60, 0.04),
    "arithmetic.product": TaskProfile((0.0, 0.2, 1.0), 1.2, 1.20, 0.05),
}


class SimulatedLearner:
    MEMORIZE = 0.0005  # familiarity gained per document in a framing
    MEMORY_CAP = 1.0
    DECAY = 2e-5  # skill lost per document seen (forgetting)

    def __init__(self, space: CellSpace, seed: int = 0):
        self.space = space
        rng = Rng(derive("sim", seed))
        self.skill = [0.0] * SKILLS
        self.profile: dict[str, TaskProfile] = {}
        cells = space.train + space.heldout_framing + space.heldout_level
        for t in sorted({task_key(c) for c in cells}):
            self.profile[t] = ARITHMETIC.get(t) or TaskProfile(
                tuple(abs(rng.gauss()) for _ in range(SKILLS)),
                rng.gauss() * 0.5,
                0.5 + rng.random(),
                0.03 + 0.05 * rng.random(),
            )
        views = sorted({(c.domain, c.view) for c in cells})
        self.view_cost = {v: 0.6 * abs(rng.gauss()) for v in views}
        feats = sorted({f for c in cells for f in FRAMINGS[c.framing].features})
        self.feature_cost = {f: 0.4 * abs(rng.gauss()) for f in feats}
        self.quirk: dict[tuple[str, str], float] = {}
        for t in self.profile:
            for f in sorted(FRAMINGS):
                self.quirk[(t, f)] = 0.3 * rng.gauss()
        self.familiar: dict[str, float] = {f: 0.0 for f in FRAMINGS}
        self._noise = Rng(derive("sim-noise", seed))

    def margin(self, cell: Cell) -> float:
        t = task_key(cell)
        p = self.profile[t]
        m = sum(l * s for l, s in zip(p.loading, self.skill))
        level_cost = LEVEL_COST.get(FRAMINGS[cell.framing].base, 1.0)
        m -= p.offset + p.slope * level_cost * (cell.difficulty - 1)
        m -= self.view_cost[(cell.domain, cell.view)]
        m -= sum(self.feature_cost[f] for f in FRAMINGS[cell.framing].features)
        m += self.quirk[(t, cell.framing)]
        m += self.familiar[cell.framing]
        return m

    def accuracy(self, cell: Cell) -> float:
        return _sigmoid(self.margin(cell))

    def train_on(self, cell: Cell) -> Outcome:
        """Answer one document (the outcome a trainer would report), then
        learn from it."""
        m = self.margin(cell)
        p = _sigmoid(m)
        correct = 1.0 if self._noise.random() < p else 0.0
        # The trainer's answer loss is a noisy view of the same margin.
        noisy = _sigmoid(m + 0.5 * self._noise.gauss())
        loss = -math.log(max(noisy, 1e-9))
        outcome = Outcome(correct=correct, soft=noisy, loss=loss)

        prof = self.profile[task_key(cell)]
        grow = prof.rate * p * (1.0 - p)
        for k in range(SKILLS):
            headroom = max(0.0, 1.0 - self.skill[k] / CEILINGS[k])
            self.skill[k] += grow * prof.loading[k] * headroom
            self.skill[k] *= 1.0 - self.DECAY
        f = cell.framing
        self.familiar[f] = min(self.MEMORY_CAP, self.familiar[f] + self.MEMORIZE)
        return outcome

    def evaluate(self) -> dict[str, float]:
        def mean(cells):
            return sum(self.accuracy(c) for c in cells) / len(cells) if cells else float("nan")

        return {
            "train": mean(self.space.train),
            "heldout_level": mean(self.space.heldout_level),
            "heldout_framing": mean(self.space.heldout_framing),
        }


def run(
    teacher: str | Teacher,
    documents: int = 20_000,
    batch: int = 32,
    seed: int = 0,
    space: CellSpace | None = None,
) -> dict[str, float]:
    """Train a simulated learner under one teacher; return final accuracy."""
    space = space or CellSpace()
    learner = SimulatedLearner(space, seed)
    t = make(teacher, space, seed) if isinstance(teacher, str) else teacher
    seen = 0
    while seen < documents:
        cells = t.choose(min(batch, documents - seen))
        outcomes = [learner.train_on(c) for c in cells]
        for c, o in zip(cells, outcomes):
            t.observe(c, o)
        seen += len(cells)
    result = learner.evaluate()
    result["mean"] = (result["train"] + result["heldout_level"] + result["heldout_framing"]) / 3
    return result


def compare(
    teachers=("fixed", "loss", "progress", "factored"),
    documents: int = 20_000,
    seeds=(0, 1, 2),
) -> dict[str, dict[str, float]]:
    """Every teacher on the same learners (same seeds), averaged."""
    space = CellSpace()
    out = {}
    for name in teachers:
        rows = [run(name, documents, seed=s, space=space) for s in seeds]
        out[name] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    return out
