"""Phrasing grammars.

A grammar maps rule names to lists of alternatives. An alternative is text
with two kinds of hole:

- ``<rule>`` expands another rule, chosen uniformly among its alternatives.
- ``{slot}`` is filled from the values the caller passes in, and its span
  in the output is recorded, so documents know which characters are slot
  values and which are framing.

``{{`` and ``}}`` are literal braces. Grammars are TOML files of
``name = ["alternative", ...]``; a domain's grammar is merged with the
shared one, and a rule defined twice is an error.

A few dozen rules multiply into thousands of surface forms, and every
rule can be read and tested, which is why framings are grammars rather
than lists or a statistical text model (``next/scenes.md``).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from odtrta.rng import Rng

_TOKEN = re.compile(r"\{\{|\}\}|<([A-Za-z0-9_.\-]+)>|\{([A-Za-z0-9_]+)\}")


@dataclass
class Expansion:
    text: str
    spans: list[tuple[int, int, str]] = field(default_factory=list)  # (start, end, slot)
    rules: list[str] = field(default_factory=list)


def _parse(alt: str) -> list[tuple[str, str]]:
    """An alternative as (kind, value) pieces: lit, rule or slot."""
    pieces: list[tuple[str, str]] = []
    pos = 0
    for m in _TOKEN.finditer(alt):
        if m.start() > pos:
            pieces.append(("lit", alt[pos : m.start()]))
        tok = m.group(0)
        if tok == "{{":
            pieces.append(("lit", "{"))
        elif tok == "}}":
            pieces.append(("lit", "}"))
        elif m.group(1):
            pieces.append(("rule", m.group(1)))
        else:
            pieces.append(("slot", m.group(2)))
        pos = m.end()
    if pos < len(alt):
        pieces.append(("lit", alt[pos:]))
    return pieces


class Grammar:
    def __init__(self, rules: Mapping[str, list[str]]):
        self._rules: dict[str, list[list[tuple[str, str]]]] = {}
        for name, alts in rules.items():
            if not isinstance(alts, list) or not alts:
                raise ValueError(f"rule {name!r} needs a non-empty list of alternatives")
            self._rules[name] = [_parse(str(a)) for a in alts]
        self._check()

    @classmethod
    def load(cls, *paths: Path | str) -> "Grammar":
        merged: dict[str, list[str]] = {}
        for p in paths:
            with open(p, "rb") as fh:
                data = _flatten(tomllib.load(fh))
            for name, alts in data.items():
                if name in merged:
                    raise ValueError(f"rule {name!r} defined twice (in {p})")
                merged[name] = alts
        return cls(merged)

    def __contains__(self, name: str) -> bool:
        return name in self._rules

    @property
    def names(self) -> list[str]:
        return sorted(self._rules)

    def _check(self) -> None:
        for name, alts in self._rules.items():
            for alt in alts:
                for kind, value in alt:
                    if kind == "rule" and value not in self._rules:
                        raise ValueError(f"rule {name!r} refers to missing rule <{value}>")
        for name in self._rules:
            self._acyclic(name, ())

    def _acyclic(self, name: str, stack: tuple[str, ...]) -> None:
        if name in stack:
            raise ValueError("grammar cycle: " + " -> ".join(stack + (name,)))
        for alt in self._rules[name]:
            for kind, value in alt:
                if kind == "rule":
                    self._acyclic(value, stack + (name,))

    def slots(self, name: str) -> set[str]:
        """Every slot a rule can ask for."""
        out: set[str] = set()
        for alt in self._rules[name]:
            for kind, value in alt:
                if kind == "slot":
                    out.add(value)
                elif kind == "rule":
                    out |= self.slots(value)
        return out

    def count(self, name: str) -> int:
        """How many distinct expansions a rule has, ignoring slot values."""
        total = 0
        for alt in self._rules[name]:
            n = 1
            for kind, value in alt:
                if kind == "rule":
                    n *= self.count(value)
            total += n
        return total

    def expand(
        self,
        name: str,
        rng: Rng,
        slots: Mapping[str, str] | None = None,
        capitalize: bool = False,
    ) -> Expansion:
        slots = slots or {}
        out: list[str] = []
        spans: list[tuple[int, int, str]] = []
        rules: list[str] = []
        length = 0

        def walk(rule: str) -> None:
            nonlocal length
            alts = self._rules[rule]
            idx = rng.below(len(alts))
            rules.append(f"{rule}#{idx}")
            for kind, value in alts[idx]:
                if kind == "lit":
                    out.append(value)
                    length += len(value)
                elif kind == "rule":
                    walk(value)
                else:
                    if value not in slots:
                        raise KeyError(f"rule {rule!r} needs slot {{{value}}}")
                    text = slots[value]
                    spans.append((length, length + len(text), value))
                    out.append(text)
                    length += len(text)

        walk(name)
        text = "".join(out)
        # Authors capitalize their own literals; only a slot value that opens
        # the sentence ("eight hundred ...") gets raised.
        if capitalize and text and text[0].islower() and any(s[0] == 0 for s in spans):
            text = text[0].upper() + text[1:]
        return Expansion(text=text, spans=spans, rules=rules)


def _flatten(data: Mapping, prefix: str = "") -> dict[str, list[str]]:
    """TOML tables become dotted rule names: [ask] add = [...] -> ask.add."""
    out: dict[str, list[str]] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value
    return out


def load_all(paths: Iterable[Path | str]) -> Grammar:
    return Grammar.load(*paths)
