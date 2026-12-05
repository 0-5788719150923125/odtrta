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
    assert a.metrics() == b.metrics()


def test_per_task_exact_match_and_sampled_difficulty():
    from odtrta.space import task_key

    s = Stream(seed=2, teacher="fixed")
    docs = s.sample(200)
    tasks = {task_key(d.cell) for d in docs}
    s.report([r for d in docs for r in fake_reports([d], correct=d.cell.difficulty <= 4)])
    m = s.metrics()
    for t in tasks:
        own = [d for d in docs if task_key(d.cell) == t]
        # Recent results weigh more, so it sits near (not at) the plain share.
        share = sum(d.cell.difficulty <= 4 for d in own) / len(own)
        assert abs(m[f"train/correct/{t}"] - share) < 0.15
        mean = sum(d.cell.difficulty for d in own) / len(own)
        assert abs(m[f"sampled/difficulty/{t}"] - mean) < 1.0
    # Eval documents count toward neither.
    s.report(fake_reports(s.sample(8, split="eval"), correct=True))
    assert {k: v for k, v in s.metrics().items() if k.startswith(("train/", "sampled/"))} == {
        k: v for k, v in m.items() if k.startswith(("train/", "sampled/"))
    }


def test_exact_match_and_shares_by_framing():
    from odtrta.framing import FRAMINGS

    s = Stream(seed=4, teacher="fixed")
    docs = s.sample(300)
    s.report([r for d in docs for r in fake_reports([d], correct=d.cell.framing.startswith("tool."))])
    m = s.metrics()
    assert m["train/correct_by_framing/tool"] == 1.0 and m["train/correct_by_framing/chat"] == 0.0
    framing = {k: v for k, v in m.items() if k.startswith("sampled/share/framing/")}
    task = {k: v for k, v in m.items() if k.startswith("sampled/share/task/")}
    assert abs(sum(framing.values()) - 1) < 1e-9 and abs(sum(task.values()) - 1) < 1e-9
    tool = sum(FRAMINGS[d.cell.framing].base == "tool" for d in docs) / len(docs)
    assert abs(framing["sampled/share/framing/tool"] - tool) < 0.05


def test_record_names_versions():
    rec = Stream().record()
    assert rec["domains"]["arithmetic"] == DocId.parse(Stream().sample(1)[0].id).version
    assert rec["rng"] == "odtrta-rng-1"
