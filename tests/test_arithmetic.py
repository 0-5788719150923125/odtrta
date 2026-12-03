"""Oracle and view tests for arithmetic: the numbers read back out of the
text a learner sees, and the answer computed from those numbers (not from
the scene, not from the task's code) matches the answer span."""

import json
import re

from odtrta.document import Cell
from odtrta.generate import build, make_id
from odtrta.rng import seed64
from odtrta.space import CellSpace

from test_numbers import parse_words


def read_number(text: str) -> int:
    t = text.strip()
    if re.fullmatch(r"-?[\d,]+", t):
        return int(t.replace(",", ""))
    return parse_words(t)


def read_value(text: str):
    if ";" in text or (", " in text and not re.fullmatch(r"[\d,]+", text)):
        sep = "; " if ";" in text else ", "
        return [read_number(x) for x in text.split(sep)]
    return read_number(text)


def compute(task: str, shown: dict):
    if task == "add":
        return shown["a"] + shown["b"]
    if task == "sub":
        return shown["a"] - shown["b"]
    if task == "mul":
        return shown["a"] * shown["b"]
    if task == "max":
        return max(shown["a"], shown["b"])
    if task == "next":
        t = shown["terms"]
        assert all(t[i + 1] - t[i] == t[1] - t[0] for i in range(len(t) - 1))
        return t[-1] + (t[1] - t[0])
    raise AssertionError(task)


def docs(per_cell=1, stride=3):
    space = CellSpace()
    cells = space.train + space.heldout_framing + space.heldout_level
    for i, cell in enumerate(cells[::stride]):
        for j in range(per_cell):
            yield build(make_id(cell, seed64("oracle", i, j)))


def question_part(doc):
    return doc.parts[0]


def test_every_answer_follows_from_the_text():
    n = 0
    for doc in docs():
        cell = doc.cell
        q = question_part(doc)
        shown = {}
        for s in q.spans:
            if s.role == "slot":
                shown[s.name] = read_value(q.content[s.start:s.end])
        assert shown, doc.id
        expected = compute(cell.task, shown)
        answer = doc.answer()
        assert answer, doc.id
        if cell.framing.endswith(".json"):
            key = re.search(r'"(\w+)"', q.content).group(1)
            assert json.loads(answer) == {key: expected}, doc.id
        else:
            assert read_number(answer) == expected, (doc.id, answer, expected)
        n += 1
    assert n > 300


def test_views_show_the_scene():
    for doc in docs(stride=7):
        scene = doc.meta["scene"]
        q = question_part(doc)
        for s in q.spans:
            if s.role != "slot":
                continue
            value = read_value(q.content[s.start:s.end])
            if s.name == "terms":
                assert value == scene["terms"]
            else:
                assert value in (scene["a"], scene["b"])


def test_difficulty_is_digits():
    for d in (1, 4, 10):
        doc = build(make_id(Cell("arithmetic", "add", d, "digits", "chat.plain"), 5))
        a = doc.meta["scene"]["a"]
        assert len(str(a)) == d


def test_tool_documents_carry_a_checkable_call():
    for doc in docs(stride=5):
        if not doc.cell.framing.startswith("tool."):
            continue
        call = doc.messages[1].tool_call
        expr = call["arguments"]["expression"]
        assert re.fullmatch(r"(max\()?\d+(, | [-+*] )\d+\)?", expr), expr
        assert doc.parts[2].content == str(doc.meta["answer"])
