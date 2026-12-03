"""Arithmetic: pairs of integers and arithmetic progressions.

Difficulty is the number of digits (1 to 10). The tasks differ in how
learnable they are for a small model, which is what the first teacher test
needs (``next/teacher.md``): comparing is quick, adding and subtracting
with carries is slow, and multiplying long numbers without a trace is out
of reach.

Answers come from Python integer arithmetic. Bump VERSION whenever any
document this domain builds could change, including its grammar file.
"""

from __future__ import annotations

from pathlib import Path

from odtrta import numbers
from odtrta.core import Domain, Holdout, Scene, Task, View
from odtrta.domains import register
from odtrta.rng import Rng

VERSION = 1


def _number(digits: int, rng: Rng) -> int:
    if digits <= 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def sample_pair(difficulty: int, rng: Rng) -> Scene:
    a = _number(difficulty, rng)
    b = _number(difficulty, rng)
    while b == a:
        b = _number(difficulty, rng)
    return {"a": a, "b": b}


def sample_progression(difficulty: int, rng: Rng) -> Scene:
    start = _number(difficulty, rng)
    step = rng.randint(1, 10 ** ((difficulty + 1) // 2) - 1)
    n = rng.randint(3, 5)
    return {"terms": [start + step * i for i in range(n)], "step": step}


class Add(Task):
    name, scene_kind = "add", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] + s["b"]

    def expression(self, s):
        return f"{s['a']} + {s['b']}"


class Sub(Task):
    """The larger minus the smaller, so answers stay non-negative."""

    name, scene_kind = "sub", "pair"

    def slots(self, s):
        return {"a": max(s["a"], s["b"]), "b": min(s["a"], s["b"])}

    def answer(self, s):
        return abs(s["a"] - s["b"])

    def expression(self, s):
        return f"{max(s['a'], s['b'])} - {min(s['a'], s['b'])}"


class Mul(Task):
    name, scene_kind = "mul", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return s["a"] * s["b"]

    def expression(self, s):
        return f"{s['a']} * {s['b']}"


class Max(Task):
    name, scene_kind = "max", "pair"

    def slots(self, s):
        return {"a": s["a"], "b": s["b"]}

    def answer(self, s):
        return max(s["a"], s["b"])

    def expression(self, s):
        return f"max({s['a']}, {s['b']})"


class Next(Task):
    name, scene_kind = "next", "progression"

    def slots(self, s):
        return {"terms": s["terms"]}

    def answer(self, s):
        return s["terms"][-1] + s["step"]

    def expression(self, s):
        return f"{s['terms'][-1]} + {s['step']}"


class Notation(View):
    """Numbers in one notation. Lists are joined with commas, or semicolons
    where the numbers themselves contain commas."""

    def __init__(self, name: str):
        self.name = name
        self.sep = "; " if name == "grouped" else ", "

    def render(self, value):
        if isinstance(value, list):
            return self.sep.join(numbers.render(v, self.name) for v in value)
        return numbers.render(value, self.name)


DOMAIN = register(
    Domain(
        name="arithmetic",
        version=VERSION,
        tasks={t.name: t for t in (Add(), Sub(), Mul(), Max(), Next())},
        views={v: Notation(v) for v in ("digits", "grouped", "words")},
        grammar_path=Path(__file__).with_name("grammar.toml"),
        samplers={"pair": sample_pair, "progression": sample_progression},
        holdout=Holdout(framings=("exercise.words", "tool.sentence"), levels=(9, 10)),
    )
)
