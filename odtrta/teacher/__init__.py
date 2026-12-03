"""Teachers decide which cells get generated next (``next/teacher.md``)."""

from __future__ import annotations

from odtrta.space import CellSpace
from odtrta.teacher.base import Outcome, Teacher
from odtrta.teacher.factored import FactoredTeacher
from odtrta.teacher.simple import FixedTeacher, LossTeacher, ProgressTeacher

TEACHERS: dict[str, type[Teacher]] = {
    t.name: t for t in (FixedTeacher, LossTeacher, ProgressTeacher, FactoredTeacher)
}


def make(name: str, space: CellSpace, seed: int = 0) -> Teacher:
    try:
        return TEACHERS[name](space, seed)
    except KeyError:
        raise KeyError(f"unknown teacher {name!r}; known: {sorted(TEACHERS)}") from None


__all__ = ["Outcome", "Teacher", "TEACHERS", "make"]
