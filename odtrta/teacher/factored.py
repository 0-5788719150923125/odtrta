"""The factored teacher: a low-rank, IRT-shaped model of the learner over the
cell's coordinates, steered by Thompson sampling over expected progress
(``next/teacher.md``).

The model, for a cell c at difficulty d:

    a_c = sum of A[x] over c's coordinates x       (task, view, framing features)
    b_c = sum of B[x] + softplus(S[task]) * (d - 1)
    P(exact answer) = sigmoid(theta . a_c - b_c)

theta is the learner's ability (rank R) and drifts during the run; A, B and
S describe the cells. Nothing is stored per cell, so 12,000 cells cost no
more than their coordinates do.

Every parameter carries a diagonal Gaussian posterior (mean, precision),
updated online by the Laplace approximation for logistic regression (the
scheme Chapelle and Li used for Thompson sampling). Ability gets process
noise each step so it keeps following the learner; cell parameters get
almost none, so change is read as the learner moving, not the cells.

Choosing: for each training cell, expected progress is the rate its
predicted accuracy is changing, sigmoid'(z) * |velocity(theta) . a_c|,
where velocity is the gap between a fast and a slow moving average of
theta. Before anything moves, a constant KAPPA keeps sampling at the
frontier (sigmoid' peaks where P = 0.5). Scores come from one posterior
draw per batch (Thompson sampling), are divided by the cell's cost, and a
FLOOR share of every batch is spread over all cells.

Pure Python: a few thousand parameters, updated per report on a CPU.
"""

from __future__ import annotations

import math
from collections import defaultdict

from odtrta.document import Cell
from odtrta.rng import Rng, derive
from odtrta.space import CellSpace, coordinates, task_key
from odtrta.teacher.base import Outcome, Teacher


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _softplus(x: float) -> float:
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


class FactoredTeacher(Teacher):
    name = "factored"

    RANK = 4
    FLOOR = 0.05
    KAPPA = 0.5
    TAU_THETA = 1e-3  # ability variance added per observation
    TAU_CELL = 1e-6  # cell-parameter variance added per observation
    FAST, SLOW = 0.02, 0.002  # moving averages of theta, per observation
    PRIOR_SLOPE = 0.5  # initial logit cost of one difficulty level

    def __init__(self, space: CellSpace, seed: int = 0):
        super().__init__(space, seed)
        r = self.RANK
        init = Rng(derive("teacher-init", self.name, seed))
        cells = space.train + space.heldout_framing + space.heldout_level
        coords = sorted({x for c in cells for x in coordinates(c)})
        tasks = sorted({task_key(c) for c in cells})
        self.A = {x: [0.3 * init.gauss() for _ in range(r)] for x in coords}
        self.QA = {x: [4.0] * r for x in coords}
        self.B = {x: 0.0 for x in coords}
        self.QB = {x: 1.0 for x in coords}
        s0 = math.log(math.expm1(self.PRIOR_SLOPE))
        self.S = {t: s0 for t in tasks}
        self.QS = {t: 1.0 for t in tasks}
        self.theta = [1.0 / math.sqrt(r)] * r
        self.Qtheta = [1.0] * r
        self.fast = list(self.theta)
        self.slow = list(self.theta)
        self._coords: dict[Cell, list[str]] = {}

    # -- the model ---------------------------------------------------------

    def _cx(self, cell: Cell) -> list[str]:
        cx = self._coords.get(cell)
        if cx is None:
            cx = self._coords[cell] = coordinates(cell)
        return cx

    def _logit(self, cell, theta, A, B, S) -> tuple[float, list[float]]:
        r = self.RANK
        a = [0.0] * r
        b = 0.0
        for x in self._cx(cell):
            ax = A[x]
            for k in range(r):
                a[k] += ax[k]
            b += B[x]
        b += _softplus(S[task_key(cell)]) * (cell.difficulty - 1)
        z = sum(theta[k] * a[k] for k in range(r)) - b
        return z, a

    def predict(self, cell: Cell) -> float:
        z, _ = self._logit(cell, self.theta, self.A, self.B, self.S)
        return _sigmoid(z)

    # -- learning from reports ---------------------------------------------

    def observe(self, cell: Cell, outcome: Outcome) -> None:
        super().observe(cell, outcome)
        obs = []
        if outcome.correct is not None:
            obs.append(outcome.correct)
        if outcome.soft is not None:
            obs.append(outcome.soft)
        if not obs:
            return
        w = 1.0 / len(obs)  # exact and soft describe one result: split its weight
        r = self.RANK
        cx = self._cx(cell)
        t = task_key(cell)
        dlev = cell.difficulty - 1

        for k in range(r):
            self.Qtheta[k] = 1.0 / (1.0 / self.Qtheta[k] + self.TAU_THETA)
        for x in cx:
            q = self.QA[x]
            for k in range(r):
                q[k] = 1.0 / (1.0 / q[k] + self.TAU_CELL)
            self.QB[x] = 1.0 / (1.0 / self.QB[x] + self.TAU_CELL)

        for y in obs:
            z, a = self._logit(cell, self.theta, self.A, self.B, self.S)
            p = _sigmoid(z)
            err = w * (y - p)
            curv = w * p * (1.0 - p)
            theta_old = list(self.theta)
            # ability: dz/dtheta_k = a_k
            for k in range(r):
                g = a[k]
                self.Qtheta[k] += curv * g * g
                self.theta[k] += err * g / self.Qtheta[k]
            # cell loadings: dz/dA[x]_k = theta_k
            for x in cx:
                ax, qx = self.A[x], self.QA[x]
                for k in range(r):
                    g = theta_old[k]
                    qx[k] += curv * g * g
                    ax[k] += err * g / qx[k]
                # difficulty offsets: dz/dB[x] = -1
                self.QB[x] += curv
                self.B[x] -= err / self.QB[x]
            # difficulty slope: dz/dS = -sigmoid(S) * (d - 1)
            if dlev:
                g = -_sigmoid(self.S[t]) * dlev
                self.QS[t] += curv * g * g
                self.S[t] += err * g / self.QS[t]

        for k in range(r):
            self.fast[k] += self.FAST * (self.theta[k] - self.fast[k])
            self.slow[k] += self.SLOW * (self.theta[k] - self.slow[k])

    # -- choosing ----------------------------------------------------------

    def _posterior_draw(self, rng: Rng):
        r = self.RANK

        def draw(m, q):
            return m + rng.gauss() / math.sqrt(q)

        theta = [draw(self.theta[k], self.Qtheta[k]) for k in range(r)]
        A = {x: [draw(v[k], self.QA[x][k]) for k in range(r)] for x, v in self.A.items()}
        B = {x: draw(v, self.QB[x]) for x, v in self.B.items()}
        S = {t: draw(v, self.QS[t]) for t, v in self.S.items()}
        return theta, A, B, S

    def _velocity(self) -> list[float]:
        return [f - s for f, s in zip(self.fast, self.slow)]

    def scores(self, cells: list[Cell], rng: Rng | None = None) -> list[float]:
        """Expected progress per unit cost for each cell, from a posterior
        draw if rng is given, else from the posterior mean."""
        if rng is not None:
            theta, A, B, S = self._posterior_draw(rng)
        else:
            theta, A, B, S = self.theta, self.A, self.B, self.S
        v = self._velocity()
        r = self.RANK
        prog, slope = [], []
        for c in cells:
            z, _ = self._logit(c, theta, A, B, S)
            _, a_mean = self._logit(c, self.theta, self.A, self.B, self.S)
            p = _sigmoid(z)
            slope.append(p * (1.0 - p))
            prog.append(abs(sum(v[k] * a_mean[k] for k in range(r))))
        scale = sum(prog) / len(prog) if prog else 0.0
        out = []
        for c, sl, pr in zip(cells, slope, prog):
            rel = pr / scale if scale > 1e-12 else 0.0
            out.append(sl * (self.KAPPA + rel) / self.space.cost(c))
        return out

    def choose(self, n: int) -> list[Cell]:
        rng = self._rng()
        cells = self.space.train
        s = self.scores(cells, rng)
        total = sum(s)
        N = len(cells)
        if total <= 0:
            weights = [1.0] * N
        else:
            weights = [(1 - self.FLOOR) * x / total + self.FLOOR / N for x in s]
        return self._draw(cells, weights, n, rng)

    # -- reading it ----------------------------------------------------------

    def frontier(self) -> dict[str, int]:
        """Per task, the highest difficulty whose mean predicted accuracy
        (over its training views and framings) is still at least 0.5."""
        by: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for c in self.space.train:
            by[task_key(c)][c.difficulty].append(self.predict(c))
        out = {}
        for t, levels in by.items():
            best = 0
            for d in sorted(levels):
                ps = levels[d]
                if sum(ps) / len(ps) >= 0.5:
                    best = d
            out[t] = best
        return out

    def metrics(self) -> dict[str, float]:
        out = super().metrics()
        for t, d in sorted(self.frontier().items()):
            out[f"teacher/frontier/{t}"] = float(d)
        out["teacher/ability_speed"] = math.sqrt(sum(x * x for x in self._velocity()))
        return out

    def state_dict(self) -> dict:
        return {
            **super().state_dict(),
            "A": self.A, "QA": self.QA, "B": self.B, "QB": self.QB,
            "S": self.S, "QS": self.QS, "theta": self.theta, "Qtheta": self.Qtheta,
            "fast": self.fast, "slow": self.slow,
        }

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        for key in ("A", "QA", "B", "QB", "S", "QS"):
            loaded = state[key]
            current = getattr(self, key)
            for x in current:  # coordinates new since the state was saved keep their prior
                if x in loaded:
                    current[x] = loaded[x]
        self.theta = list(state["theta"])
        self.Qtheta = list(state["Qtheta"])
        self.fast = list(state["fast"])
        self.slow = list(state["slow"])
