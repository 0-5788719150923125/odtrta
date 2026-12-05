"""Roadmap step 2, before any GPU: teachers against simulated learners."""

import json

import pytest

from odtrta.document import Cell
from odtrta.simulate import SimulatedLearner, compare, run
from odtrta.space import CellSpace, task_key
from odtrta.teacher import TEACHERS, Outcome, make


@pytest.fixture(scope="module")
def space():
    return CellSpace()


def test_outcome_from_report():
    o = Outcome.from_report({"correct": True, "loss": {"answer": 0.5}, "tokens": {"answer": 2}})
    assert o.correct == 1.0 and o.loss == 0.5 and abs(o.soft - 0.36787944) < 1e-6


@pytest.mark.parametrize("name", sorted(TEACHERS))
def test_teachers_choose_training_cells_and_resume(space, name):
    t = make(name, space, seed=2)
    learner = SimulatedLearner(space, 0)
    for c in t.choose(64):
        assert space.is_train(c)
        t.observe(c, learner.train_on(c))
    state = json.loads(json.dumps(t.state_dict()))
    u = make(name, space, seed=2)
    u.load_state_dict(state)
    assert t.choose(16) == u.choose(16)


def test_factored_finds_the_frontier(space):
    t = make("factored", space, 0)
    learner = SimulatedLearner(space, 0)
    for _ in range(150):
        for c in t.choose(32):
            t.observe(c, learner.train_on(c))
    frontier = t.frontier()
    for task in space.tasks:
        levels = sorted({c.difficulty for c in space.train if task_key(c) == task})
        true = 0
        for d in levels:
            cells = [c for c in space.train if task_key(c) == task and c.difficulty == d]
            if sum(learner.accuracy(c) for c in cells) / len(cells) >= 0.5:
                true = d
        assert abs(frontier[task] - true) <= 1, (task, frontier[task], true)


def test_factored_leaves_impossible_cells_at_the_floor(space):
    t = make("factored", space, 0)
    learner = SimulatedLearner(space, 0)
    picked = []
    for step in range(200):
        cells = t.choose(32)
        for c in cells:
            t.observe(c, learner.train_on(c))
        if step >= 100:
            picked += cells
    # Long multiplication is out of reach, except where a calculator does it.
    hopeless = [c for c in picked if c.task == "mul" and c.difficulty >= 7 and not c.framing.startswith("tool.")]
    assert len(hopeless) / len(picked) < 0.03
    assert max(learner.accuracy(c) for c in hopeless) < 0.05


def test_prior_weight_follows_the_fit(space):
    """Where the factored model fits and results per cell are few, the prior
    is trusted; where cells disagree with it and results are plentiful, their
    own records take over."""
    from odtrta.document import Cell

    t = make("factored", space, 0)
    learner = SimulatedLearner(space, 0)
    for _ in range(100):
        for c in t.choose(32):
            t.observe(c, learner.train_on(c))
    assert t.prior_weight >= 16

    # A learner the model can't describe: every cell's accuracy is arbitrary.
    from odtrta.rng import Rng

    rng = Rng("arbitrary")
    truth = {c: rng.random() for c in space.train}
    u = make("factored", space, 0)
    for _ in range(300):
        for c in u.choose(32):
            u.observe(c, Outcome(correct=float(rng.random() < truth[c])))
    assert u.prior_weight <= 4


def test_factored_beats_the_baselines(space):
    res = compare(documents=3000, seeds=(0, 1))
    best_simple = max(res[n]["mean"] for n in ("fixed", "loss", "progress"))
    assert res["factored"]["mean"] > best_simple + 0.03, res


@pytest.mark.slow
def test_factored_beats_the_baselines_longer(space):
    res = compare(documents=20_000, seeds=(0, 1, 2))
    best_simple = max(res[n]["mean"] for n in ("fixed", "loss", "progress"))
    assert res["factored"]["mean"] > best_simple, res
