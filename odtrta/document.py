"""Documents: typed parts with role spans, optional chat messages, and an id
that rebuilds the document exactly.

Everything here is plain data (strings, numbers, lists, dicts), so a
document serializes to JSON without pickling and can cross a process or a
network boundary unchanged (``next/interface.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# Roles a span can carry. Text outside every span is framing.
ROLES = ("framing", "slot", "context", "answer", "call")

SPLITS = ("train", "eval")


@dataclass(frozen=True, order=True)
class Cell:
    """(domain, task, difficulty, view, framing): what a document is."""

    domain: str
    task: str
    difficulty: int
    view: str
    framing: str

    def key(self) -> str:
        return f"{self.domain}/{self.task}/{self.difficulty}/{self.view}/{self.framing}"


@dataclass(frozen=True)
class DocId:
    cell: Cell
    version: int
    seed: int

    def __str__(self) -> str:
        c = self.cell
        return (
            f"{c.domain}@{self.version}/{c.task}/{c.difficulty}/{c.view}/"
            f"{c.framing}/{self.seed:016x}"
        )

    @classmethod
    def parse(cls, text: str) -> "DocId":
        try:
            head, task, difficulty, view, framing, seed = text.split("/")
            domain, version = head.split("@")
            return cls(
                Cell(domain, task, int(difficulty), view, framing),
                int(version),
                int(seed, 16),
            )
        except ValueError as exc:
            raise ValueError(f"not an odtrta document id: {text!r}") from exc


@dataclass
class Span:
    start: int
    end: int
    role: str
    name: str = ""

    def to_dict(self) -> dict:
        d = {"start": self.start, "end": self.end, "role": self.role}
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class Part:
    """One piece of content in one modality. Text parts hold a string; other
    modalities will hold raw media (pixels, a waveform with its rate)."""

    modality: str
    content: Any
    spans: list[Span] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "modality": self.modality,
            "content": self.content,
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass
class Message:
    """A chat turn: a role and the parts it holds. ``tool_call`` holds a
    structured call ({"name", "arguments"}) for consumers whose chat format
    renders calls itself."""

    role: str
    parts: list[int]
    tool_call: dict | None = None
    name: str = ""

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"role": self.role, "parts": list(self.parts)}
        if self.tool_call is not None:
            d["tool_call"] = self.tool_call
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class Document:
    id: str
    parts: list[Part]
    messages: list[Message] | None = None
    split: str = "train"
    license: str = "odtrta"
    meta: dict = field(default_factory=dict)

    @property
    def cell(self) -> Cell:
        return DocId.parse(self.id).cell

    @property
    def is_chat(self) -> bool:
        return self.messages is not None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "id": self.id,
            "split": self.split,
            "license": self.license,
            "parts": [p.to_dict() for p in self.parts],
            "meta": self.meta,
        }
        if self.messages is not None:
            d["messages"] = [m.to_dict() for m in self.messages]
        return d

    def to_json(self) -> str:
        """Canonical JSON: the byte-for-byte form rebuild tests compare."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def text(self) -> str:
        """All text parts joined by blank lines (a quick human-readable view)."""
        return "\n\n".join(p.content for p in self.parts if p.modality == "text")

    def answer(self) -> str:
        """The text of the answer span(s)."""
        out = []
        for p in self.parts:
            for s in p.spans:
                if s.role == "answer":
                    out.append(p.content[s.start : s.end])
        return " ".join(out)
