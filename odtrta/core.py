"""The four layers: scene, view, task, framing (``next/scenes.md``).

- A **scene** is plain data (a dict of numbers, lists, strings) sampled by a
  domain at a difficulty. No text, no pixels.
- A **view** shows a scene's values in one notation or modality.
- A **task** asks something of a scene and computes the answer from it.
- A **framing** turns a task, a view and a scene into a document
  (``odtrta/framing.py``); framings are shared by every domain.

Each layer draws from its own keyed random stream, so changing the framing
leaves the scene untouched (``next/engineering.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odtrta.grammar import Grammar
from odtrta.rng import Rng

Scene = dict[str, Any]


class View:
    """Shows a scene's values. Text views render numbers and lists of them."""

    name: str = ""
    modality: str = "text"
    cost: float = 1.0  # relative generation cost, used by the teacher

    def render(self, value: Any) -> str:
        raise NotImplementedError


class Task:
    """Something asked of a scene, with an answer computed from it.

    Its phrasing lives in the domain grammar under ``ask.<name>`` (the
    question), ``say.<name>`` (the answer as a sentence, with an ``{answer}``
    slot) and ``state.<name>`` (a bare statement of the fact).
    """

    name: str = ""
    scene_kind: str = ""
    levels: int = 10  # difficulty runs 1..levels

    def slots(self, scene: Scene) -> dict[str, Any]:
        """The values a question shows, before a view renders them."""
        raise NotImplementedError

    def answer(self, scene: Scene) -> Any:
        raise NotImplementedError

    def expression(self, scene: Scene) -> str | None:
        """A calculator expression whose value is the answer, for tool
        framings; None if the task has no natural one."""
        return None


@dataclass
class Holdout:
    """Combinations a domain never trains on, kept for measuring gaps."""

    framings: tuple[str, ...] = ()
    levels: tuple[int, ...] = ()  # held-out difficulty levels (the top of the range)


@dataclass
class Domain:
    name: str
    version: int
    tasks: dict[str, Task]
    views: dict[str, View]
    grammar_path: Path
    samplers: dict[str, Any]  # scene kind -> fn(difficulty, rng) -> Scene
    holdout: Holdout = field(default_factory=Holdout)
    _grammar: Grammar | None = None

    def sample_scene(self, kind: str, difficulty: int, rng: Rng) -> Scene:
        return self.samplers[kind](difficulty, rng)

    def grammar(self) -> Grammar:
        if self._grammar is None:
            from odtrta.framing import SHARED_GRAMMAR

            self._grammar = Grammar.load(SHARED_GRAMMAR, self.grammar_path)
        return self._grammar
