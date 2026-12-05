"""The step 3 test: predictions scored before anything learns."""

import json

from odtrta.calibrate import Calibration, replay
from odtrta.simulate import SimulatedLearner
from odtrta.space import CellSpace
from odtrta.stream import Stream


def _reports(n=1500, seed=0):
    space = CellSpace()
    learner = SimulatedLearner(space, seed)
    s = Stream(seed=seed, teacher="fixed")
    out = []
    for step, d in enumerate(s.sample(n)):
        o = learner.train_on(d.cell)
        out.append({"step": step, "split": "train", "id": d.id, "correct": bool(o.correct)})
    return out


def test_replay_scores_every_predictor():
    reports = _reports()
    res = replay((json.dumps(r) for r in reports), start_step=500)
    assert res["count"] == 1000
    assert set(res) == {"factored", "prior", "task_average", "cell_average", "count"}
    # The simulated learner has the structure the factored model assumes.
    assert res["prior"] < res["task_average"] and res["factored"] < res["cell_average"]


def test_state_round_trip_and_old_states():
    space = CellSpace()
    a = Calibration(space, seed=1)
    reports = _reports(300)
    a.observe_reports(reports[:200])
    b = Calibration(space, seed=1)
    b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    a.observe_reports(reports[200:])
    b.observe_reports(reports[200:])
    assert a.metrics() == b.metrics()
    # A state saved before the per-cell baseline existed restarts the tallies.
    c = Calibration(space, seed=1)
    c.load_state_dict({"task": {}, "loss": {"factored": 5.0, "task_average": 6.0, "count": 10.0}})
    assert c.metrics() == {}
