"""The consumer's interface: declare what you accept, sample, report back.

    stream = Stream(seed=0)
    docs = stream.sample(32)                 # training documents
    probes = stream.sample(16, split="eval") # held-out pairs, never train on these
    stream.report([{"id": d.id, "correct": True,
                    "loss": {"answer": 0.12}, "tokens": {"answer": 3}}])
    stream.metrics()                         # learner, curriculum and teacher state, for a dashboard

A consumer that never reports still gets a never-repeating dataset; the
teacher then has nothing to steer by (``next/interface.md``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping

from odtrta.document import Cell, DocId, Document
from odtrta.framing import FRAMINGS
from odtrta.generate import build, make_id
from odtrta.rng import SPEC, Rng, derive, seed64
from odtrta.space import Accepts, CellSpace, task_key
from odtrta.teacher import Outcome, make

GAP_DECAY = 0.995  # how fast old eval results fade from the gap estimates
TASK_DECAY = 0.995  # per document on a task: how fast old results and samples fade
SHARE_DECAY = 0.999  # per document sampled: how fast the curriculum's shares fade


class Stream:
    def __init__(self, seed: int = 0, teacher: str = "factored", accepts: Accepts | None = None):
        self.seed = seed
        self.space = CellSpace(accepts)
        self.teacher = make(teacher, self.space, seed)
        self.counters = Counter()
        self._pending: dict[str, tuple[str, str, float | None]] = {}
        # (gap, side) -> [decayed score sum, decayed count, decayed predicted sum]
        self._gaps: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        # task -> [decayed exact-match sum, decayed count], from training reports
        self._correct: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        # task -> [decayed difficulty sum, decayed count], from training samples
        self._difficulty: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        # framing base -> [decayed exact-match sum, decayed count], from training reports
        self._framing_correct: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        # "task/<task>" and "framing/<base>" -> decayed count of documents sampled
        self._shares: dict[str, float] = defaultdict(float)

    # -- sampling ------------------------------------------------------------

    def _seed(self, split: str) -> int:
        self.counters[f"seed/{split}"] += 1
        return seed64("doc", self.seed, split, self.counters[f"seed/{split}"])

    def _fits(self, doc: Document) -> bool:
        limit = self.space.accepts.max_chars
        return limit is None or sum(len(p.content) for p in doc.parts if p.modality == "text") <= limit

    def sample(self, n: int, split: str = "train") -> list[Document]:
        if split == "train":
            return self._sample_train(n)
        if split == "eval":
            return self._sample_eval(n)
        raise ValueError(f"split must be 'train' or 'eval', not {split!r}")

    def _sample_train(self, n: int) -> list[Document]:
        out: list[Document] = []
        tries = 0
        while len(out) < n:
            for cell in self.teacher.choose(n - len(out)):
                doc = build(make_id(cell, self._seed("train")))
                if self._fits(doc):
                    out.append(doc)
                    _decay(self._difficulty[task_key(cell)], float(cell.difficulty))
                    self._count_share(cell)
                else:
                    self.counters["too_long"] += 1
            tries += 1
            if tries > 20 and not out:
                raise RuntimeError("no document fits the consumer's max_chars")
        self.counters["sampled/train"] += len(out)
        return out

    def _count_share(self, cell: Cell) -> None:
        for k in self._shares:
            self._shares[k] *= SHARE_DECAY
        self._shares[f"task/{task_key(cell)}"] += 1.0
        self._shares[f"framing/{FRAMINGS[cell.framing].base}"] += 1.0

    def _sample_eval(self, n: int) -> list[Document]:
        """About n documents, as n // 2 pairs that differ in one thing. Framing pairs share the scene (the
        same seed and difficulty): one in a held-out framing, one in a seen
        framing that shares a feature with it. Difficulty pairs put a
        held-out level next to the top trained level."""
        self.counters["eval_batches"] += 1
        rng = Rng(derive("eval", self.seed, self.counters["eval_batches"]))
        kinds = [k for k, cells in (("framing", self.space.heldout_framing),
                                    ("difficulty", self.space.heldout_level)) if cells]
        if not kinds:
            return []
        out: list[Document] = []
        pairs = max(1, n // 2)
        for i in range(pairs * 10):
            if len(out) >= 2 * pairs:
                break
            kind = kinds[i % len(kinds)]
            pair = self._pair(kind, rng)
            if pair is None:
                continue
            seed = self._seed("eval")
            self.counters["eval_pairs"] += 1
            pid = self.counters["eval_pairs"]
            for side, cell in zip(("heldout", "seen"), pair):
                doc = build(make_id(cell, seed))
                doc.split = "eval"
                doc.meta["eval"] = {"gap": kind, "side": side, "pair": pid}
                self._pending[doc.id] = (kind, side, self.teacher.predict(cell))
                out.append(doc)
        self.counters["sampled/eval"] += len(out)
        return out

    def _pair(self, kind: str, rng: Rng) -> tuple[Cell, Cell] | None:
        if kind == "framing":
            held = rng.choice(self.space.heldout_framing)
            feats = set(FRAMINGS[held.framing].features)
            seen = [
                f for f in sorted(FRAMINGS)
                if feats & set(FRAMINGS[f].features)
                and self.space.is_train(Cell(held.domain, held.task, held.difficulty, held.view, f))
            ]
            if not seen:
                return None
            f = rng.choice(seen)
            return held, Cell(held.domain, held.task, held.difficulty, held.view, f)
        held = rng.choice(self.space.heldout_level)
        top = self.space.top_trained_level(held)
        seen = Cell(held.domain, held.task, top, held.view, held.framing)
        return (held, seen) if self.space.is_train(seen) else None

    # -- reports -------------------------------------------------------------

    def report(self, reports: Iterable[Mapping]) -> None:
        for r in reports:
            doc_id = r.get("id")
            if doc_id is None:
                # Real sources report by name; the teacher doesn't model them yet.
                self.counters["reports/source"] += 1
                continue
            outcome = Outcome.from_report(r)
            pending = self._pending.pop(doc_id, None)
            if pending is not None:
                self._observe_gap(pending, outcome)
                self.counters["reports/eval"] += 1
                continue
            try:
                parsed = DocId.parse(doc_id)
            except ValueError:
                self.counters["reports/ignored"] += 1
                continue
            if self.space.versions.get(parsed.cell.domain) != parsed.version or not self.space.is_train(parsed.cell):
                self.counters["reports/ignored"] += 1
                continue
            self.teacher.observe(parsed.cell, outcome)
            if outcome.correct is not None:
                _decay(self._correct[task_key(parsed.cell)], outcome.correct)
                _decay(self._framing_correct[FRAMINGS[parsed.cell.framing].base], outcome.correct)
            self.counters["reports/train"] += 1

    def _observe_gap(self, pending: tuple[str, str, float | None], outcome: Outcome) -> None:
        kind, side, predicted = pending
        y = outcome.score
        if y is None:
            return
        acc = self._gaps[(kind, side)]
        acc[0] = acc[0] * GAP_DECAY + y
        acc[1] = acc[1] * GAP_DECAY + 1.0
        acc[2] = acc[2] * GAP_DECAY + (predicted if predicted is not None else 0.0)

    # -- reading it ------------------------------------------------------------

    def metrics(self) -> dict[str, float]:
        """``train/correct/<task>``: exact match on training documents, the
        learner's own curve; ``train/correct_by_framing/<base>``, the same by
        framing base (a tool that computes the answer makes a very different
        task of it). ``sampled/difficulty/<task>``: the mean level generated,
        the curriculum's climb. These fade per document on their key
        (``TASK_DECAY``). ``sampled/share/task/<task>`` and
        ``sampled/share/framing/<base>``: what share of recent documents the
        curriculum gave each (``SHARE_DECAY``). Then held-out results and
        their gaps, the teacher's own state, and counts."""
        out = dict(self.teacher.metrics())
        tables = (
            ("train/correct", self._correct),
            ("train/correct_by_framing", self._framing_correct),
            ("sampled/difficulty", self._difficulty),
        )
        for name, table in tables:
            for task, (total, n) in sorted(table.items()):
                if n > 0:
                    out[f"{name}/{task}"] = total / n
        for group in ("task", "framing"):
            keys = [k for k in self._shares if k.startswith(group + "/")]
            total = sum(self._shares[k] for k in keys)
            for k in sorted(keys):
                out[f"sampled/share/{k}"] = self._shares[k] / total
        for kind in ("framing", "difficulty"):
            sides = {}
            for side in ("seen", "heldout"):
                s, n, pred = self._gaps.get((kind, side), (0.0, 0.0, 0.0))
                if n > 0:
                    sides[side] = s / n
                    out[f"eval/{kind}/{side}"] = s / n
                    if self.teacher.predict(self.space.train[0]) is not None:
                        out[f"eval/{kind}/{side}_predicted"] = pred / n
            if len(sides) == 2:
                out[f"gap/{kind}"] = sides["seen"] - sides["heldout"]
        for k, v in sorted(self.counters.items()):
            if not k.startswith("seed/"):
                out[f"count/{k}"] = float(v)
        return out

    def record(self) -> dict:
        """What a run needs to log to rebuild everything it saw."""
        from odtrta import __version__, domains

        return {
            "odtrta": __version__,
            "rng": SPEC,
            "seed": self.seed,
            "teacher": self.teacher.name,
            "domains": dict(self.space.versions),
            "holdout": {
                name: {
                    "framings": list(domains.get(name).holdout.framings),
                    "levels": list(domains.get(name).holdout.levels),
                }
                for name in self.space.versions
            },
        }

    def state_dict(self) -> dict:
        return {
            "record": self.record(),
            "counters": dict(self.counters),
            "teacher": self.teacher.state_dict(),
            "gaps": {f"{k}|{s}": v for (k, s), v in self._gaps.items()},
            "correct": dict(self._correct),
            "difficulty": dict(self._difficulty),
            "framing_correct": dict(self._framing_correct),
            "shares": dict(self._shares),
        }

    def load_state_dict(self, state: dict) -> None:
        rec = state["record"]
        if rec["seed"] != self.seed or rec["teacher"] != self.teacher.name:
            raise ValueError("state belongs to a stream with a different seed or teacher")
        self.counters = Counter(state["counters"])
        self.teacher.load_state_dict(state["teacher"])
        self._gaps = defaultdict(lambda: [0.0, 0.0, 0.0])
        for key, v in state["gaps"].items():
            kind, side = key.split("|")
            self._gaps[(kind, side)] = list(v)
        self._correct = defaultdict(lambda: [0.0, 0.0], {k: list(v) for k, v in state["correct"].items()})
        self._difficulty = defaultdict(lambda: [0.0, 0.0], {k: list(v) for k, v in state["difficulty"].items()})
        # Absent from states saved before they were tracked.
        self._framing_correct = defaultdict(
            lambda: [0.0, 0.0], {k: list(v) for k, v in (state.get("framing_correct") or {}).items()}
        )
        self._shares = defaultdict(float, state.get("shares") or {})


def _decay(acc: list[float], y: float) -> None:
    acc[0] = acc[0] * TASK_DECAY + y
    acc[1] = acc[1] * TASK_DECAY + 1.0
