"""Build a document from its id: the one pure function everything rests on."""

from __future__ import annotations

from odtrta import domains
from odtrta.document import Cell, DocId, Document
from odtrta.framing import FRAMINGS, build as build_framing
from odtrta.rng import Rng, derive


class VersionMismatch(ValueError):
    pass


def scene_key(domain: str, version: int, kind: str, difficulty: int, seed: int) -> str:
    # Keyed by the scene kind, not the task or framing: every task and framing
    # of one kind sees the same scene for the same (difficulty, seed).
    return derive("scene", f"{domain}@{version}", kind, difficulty, f"{seed:016x}")


def framing_key(domain: str, version: int, framing: str, seed: int) -> str:
    return derive("framing", f"{domain}@{version}", framing, f"{seed:016x}")


def make_id(cell: Cell, seed: int) -> DocId:
    return DocId(cell, domains.get(cell.domain).version, seed)


def build(doc_id: DocId | str) -> Document:
    if isinstance(doc_id, str):
        doc_id = DocId.parse(doc_id)
    cell = doc_id.cell
    domain = domains.get(cell.domain)
    if doc_id.version != domain.version:
        raise VersionMismatch(
            f"{doc_id} was built by {cell.domain}@{doc_id.version}; "
            f"installed is {cell.domain}@{domain.version}"
        )
    try:
        task = domain.tasks[cell.task]
        view = domain.views[cell.view]
        framing = FRAMINGS[cell.framing]
    except KeyError as exc:
        raise ValueError(f"{doc_id}: unknown coordinate {exc}") from None
    if not 1 <= cell.difficulty <= task.levels:
        raise ValueError(f"{doc_id}: difficulty outside 1..{task.levels}")
    if not framing.supports(task):
        raise ValueError(f"{doc_id}: framing {framing.name} does not support {task.name}")

    scene = domain.sample_scene(
        task.scene_kind,
        cell.difficulty,
        Rng(scene_key(domain.name, domain.version, task.scene_kind, cell.difficulty, doc_id.seed)),
    )
    rng = Rng(framing_key(domain.name, domain.version, framing.name, doc_id.seed))
    return build_framing(domain, task, view, framing, scene, rng, str(doc_id))
