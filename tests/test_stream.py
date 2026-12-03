import json

from odtrta import Accepts, Stream
from odtrta.document import DocId


def fake_reports(docs, correct=True):
    return [{"id": d.id, "correct": correct, "loss": {"answer": 0.1}, "tokens": {"answer": 2}} for d in docs]


def test_sample_report_metrics():
    s = Stream(seed=3)
    docs = s.sample(16)
    assert len(docs) == 16 and all(d.split == "train" for d in docs)
    assert all(s.space.is_train(d.cell) for d in docs)
    s.report(fake_reports(docs))
    m = s.metrics()
    assert m["count/reports/train"] == 16
    assert all(json.loads(d.to_json())["id"] == d.id for d in docs)


def test_streams_are_reproducible():
    a = [d.id for d in Stream(seed=7).sample(10)]
    b = [d.id for d in Stream(seed=7).sample(10)]
    assert a == b
    assert a != [d.id for d in Stream(seed=8).sample(10)]


def test_eval_pairs_and_gaps():
    s = Stream(seed=1)
    ev = s.sample(20, split="eval")
    assert len(ev) == 20 and all(d.split == "eval" for d in ev)
    for held, seen in zip(ev[::2], ev[1::2]):
        assert held.meta["eval"]["pair"] == seen.meta["eval"]["pair"]
        assert held.meta["eval"]["side"] == "heldout" and seen.meta["eval"]["side"] == "seen"
        if held.meta["eval"]["gap"] == "framing":
            assert held.meta["scene"] == seen.meta["scene"]  # same scene, different framing
            assert held.cell.framing != seen.cell.framing
        else:
            assert held.cell.difficulty > seen.cell.difficulty
        assert not s.space.is_train(held.cell) and s.space.is_train(seen.cell)
    s.report([{"id": d.id, "correct": d.meta["eval"]["side"] == "seen"} for d in ev])
    m = s.metrics()
    assert m["gap/framing"] == 1.0 and m["gap/difficulty"] == 1.0
    assert "eval/framing/seen_predicted" in m
    assert "count/reports/train" not in m  # eval reports never reach the teacher


def test_accepts_filters_framings_and_length():
    s = Stream(accepts=Accepts(chat=False, max_chars=120))
    docs = s.sample(30)
    assert all(not d.is_chat for d in docs)
    assert all(len(d.text()) <= 120 for d in docs)


def test_reports_for_unknown_ids_are_ignored():
    s = Stream()
    s.report([{"id": "nope"}, {"source": "wikipedia", "loss": {"all": 2.0}}])
    m = s.metrics()
    assert m["count/reports/ignored"] == 1 and m["count/reports/source"] == 1


def test_state_round_trip_continues_identically():
    a = Stream(seed=5)
    a.report(fake_reports(a.sample(64), correct=False))
    state = json.loads(json.dumps(a.state_dict()))
    b = Stream(seed=5)
    b.load_state_dict(state)
    assert [d.id for d in a.sample(8)] == [d.id for d in b.sample(8)]


def test_record_names_versions():
    rec = Stream().record()
    assert rec["domains"]["arithmetic"] == DocId.parse(Stream().sample(1)[0].id).version
    assert rec["rng"] == "odtrta-rng-1"
