"""Framings: how a task, a view and a scene become one document.

A framing name is ``<base>.<format>``: the base is the document's shape
(a chat turn, a tool call, a textbook exercise, a bare statement) and the
format is the form the answer takes (the number as shown, in words, in a
sentence, as JSON). Formats other than ``plain`` come with an instruction
that asks for them, so following the instruction is part of getting the
answer right, and correct by construction.

The base and the format are the framing's features: the teacher's learner
model gives each feature its own vector, so a held-out combination
(exercise.words, say) still gets a prediction from its parts
(``next/teacher.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from odtrta import numbers
from odtrta.core import Domain, Scene, Task, View
from odtrta.document import Document, Message, Part, Span
from odtrta.rng import Rng

SHARED_GRAMMAR = Path(__file__).with_name("framings.toml")

TOOL_NAME = "calculator"


@dataclass(frozen=True)
class Framing:
    name: str
    base: str
    fmt: str
    needs_chat: bool = False
    needs_tools: bool = False

    @property
    def features(self) -> tuple[str, str]:
        return (self.base, self.fmt)

    def supports(self, task: Task) -> bool:
        if self.base == "tool":
            return type(task).expression is not Task.expression
        return True


def _framings() -> dict[str, Framing]:
    out = {}
    for base, fmts, chat, tools in [
        ("chat", ("plain", "words", "sentence", "json"), True, False),
        ("tool", ("plain", "sentence"), True, True),
        ("exercise", ("plain", "words"), False, False),
        ("statement", ("plain",), False, False),
    ]:
        for fmt in fmts:
            f = Framing(f"{base}.{fmt}", base, fmt, chat, tools)
            out[f.name] = f
    return out


FRAMINGS: dict[str, Framing] = _framings()


class _Text:
    """Builds a string while keeping role spans aligned to it."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.spans: list[Span] = []
        self.length = 0

    def add(self, text: str, spans: list[Span] | None = None) -> None:
        for s in spans or ():
            self.spans.append(Span(s.start + self.length, s.end + self.length, s.role, s.name))
        self.chunks.append(text)
        self.length += len(text)

    def part(self) -> Part:
        return Part("text", "".join(self.chunks), sorted(self.spans, key=lambda s: (s.start, s.end)))


def _roles(expansion, slot_names: set[str]) -> list[Span]:
    """Grammar slot spans as document roles: scene values are slots, the
    answer is the answer, and filler slots (an exercise number) are framing."""
    out = []
    for start, end, name in expansion.spans:
        if name == "answer":
            out.append(Span(start, end, "answer"))
        elif name in slot_names:
            out.append(Span(start, end, "slot", name))
    return out


def build(
    domain: Domain,
    task: Task,
    view: View,
    framing: Framing,
    scene: Scene,
    rng: Rng,
    doc_id: str,
) -> Document:
    g = domain.grammar()
    raw = task.slots(scene)
    slots = {k: view.render(v) for k, v in raw.items()}
    names = set(slots)
    value = task.answer(scene)
    rules: list[str] = []
    state: dict[str, Any] = {}  # choices shared between question and answer

    def expand(rule: str, extra: dict[str, str] | None = None, cap: bool = False):
        e = g.expand(rule, rng, {**slots, **(extra or {})}, capitalize=cap)
        rules.extend(e.rules)
        return e

    def question_with_instruction() -> _Text:
        q = expand(f"ask.{task.name}", cap=True)
        extra = {}
        if framing.fmt == "json":
            key = expand("json_key").text
            extra["key"] = key
            state["key"] = key
        ins = expand(f"instruct.{framing.fmt}", extra)
        t = _Text()
        if not ins.text:
            t.add(q.text, _roles(q, names))
            return t
        order = rng.below(3)
        if order == 0:
            t.add(q.text, _roles(q, names))
            t.add(" " + ins.text)
        elif order == 1:
            t.add(q.text, _roles(q, names))
            t.add("\n" + ins.text)
        else:
            t.add(ins.text + " ")
            t.add(q.text, _roles(q, names))
        return t

    def answer_text() -> _Text:
        t = _Text()
        if framing.fmt == "plain":
            s = view.render(value)
            t.add(s, [Span(0, len(s), "answer")])
        elif framing.fmt == "words":
            s = numbers.words(value)
            t.add(s, [Span(0, len(s), "answer")])
        elif framing.fmt == "sentence":
            e = expand(f"say.{task.name}", {"answer": view.render(value)}, cap=True)
            t.add(e.text, _roles(e, names))
        elif framing.fmt == "json":
            s = json.dumps({state["key"]: value})
            t.add(s, [Span(0, len(s), "answer")])
        else:
            raise ValueError(f"unknown answer format {framing.fmt!r}")
        return t

    parts: list[Part] = []
    messages: list[Message] | None = None

    if framing.base == "chat":
        user = question_with_instruction().part()
        reply = answer_text().part()
        parts = [user, reply]
        messages = [Message("user", [0]), Message("assistant", [1])]

    elif framing.base == "tool":
        user = question_with_instruction().part()
        expr = task.expression(scene)
        call = {"name": TOOL_NAME, "arguments": {"expression": expr}}
        call_text = json.dumps(call, sort_keys=True)
        call_part = Part("text", call_text, [Span(0, len(call_text), "call")])
        result = numbers.digits(value)
        result_part = Part("text", result, [Span(0, len(result), "context")])
        reply = answer_text().part()
        parts = [user, call_part, result_part, reply]
        messages = [
            Message("user", [0]),
            Message("assistant", [1], tool_call=call),
            Message("tool", [2], name=TOOL_NAME),
            Message("assistant", [3]),
        ]

    elif framing.base == "exercise":
        t = _Text()
        head = expand("exercise.head", {"n": str(rng.randint(1, 40))})
        if head.text:
            t.add(head.text + (" " if rng.below(2) else "\n"))
        q = question_with_instruction()
        t.add("".join(q.chunks), q.spans)
        label = expand("exercise.answer")
        t.add("\n" + label.text + " ")
        a = answer_text()
        t.add("".join(a.chunks), a.spans)
        parts = [t.part()]

    elif framing.base == "statement":
        e = expand(f"state.{task.name}", {"answer": view.render(value)}, cap=True)
        t = _Text()
        t.add(e.text, _roles(e, names))
        parts = [t.part()]

    else:
        raise ValueError(f"unknown framing base {framing.base!r}")

    meta = {
        "scene": scene,
        "answer": value,
        "features": list(framing.features),
        "rules": rules,
    }
    return Document(id=doc_id, parts=parts, messages=messages, meta=meta)
