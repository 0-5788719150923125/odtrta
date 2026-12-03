"""Every document rebuilds from its id, byte for byte; layers draw from their
own streams; and output never changes without a domain version bump."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from odtrta import domains
from odtrta.document import Cell, DocId
from odtrta.generate import VersionMismatch, build, make_id
from odtrta.rng import seed64
from odtrta.space import CellSpace

GOLDEN = Path(__file__).with_name("golden")


def test_rebuild_is_byte_for_byte():
    space = CellSpace()
    for i, cell in enumerate(space.train[::11]):
        doc_id = make_id(cell, seed64("rebuild", i))
        assert build(doc_id).to_json() == build(str(doc_id)).to_json()


def test_id_round_trip():
    doc_id = make_id(Cell("arithmetic", "mul", 3, "words", "chat.json"), 0xDEADBEEF)
    assert DocId.parse(str(doc_id)) == doc_id
    assert build(doc_id).id == str(doc_id)


def test_changing_framing_or_view_keeps_the_scene():
    base = Cell("arithmetic", "add", 5, "digits", "chat.plain")
    scene = build(make_id(base, 42)).meta["scene"]
    for framing in ("chat.words", "exercise.plain", "statement.plain", "tool.plain"):
        for view in ("digits", "words", "grouped"):
            c = Cell("arithmetic", "add", 5, view, framing)
            assert build(make_id(c, 42)).meta["scene"] == scene
    # Tasks over the same scene kind share it too.
    sub = Cell("arithmetic", "sub", 5, "digits", "chat.plain")
    assert build(make_id(sub, 42)).meta["scene"] == scene


def test_wrong_version_is_refused():
    good = make_id(Cell("arithmetic", "add", 2, "digits", "chat.plain"), 1)
    bad = DocId(good.cell, good.version + 1, good.seed)
    with pytest.raises(VersionMismatch):
        build(bad)


def _golden_ids(domain_name: str) -> list[str]:
    space = CellSpace()
    cells = [c for c in space.train + space.heldout_framing + space.heldout_level if c.domain == domain_name]
    return [str(make_id(c, seed64("golden", i))) for i, c in enumerate(cells[::17])]


def _digest(doc_id: str) -> str:
    return hashlib.sha256(build(doc_id).to_json().encode()).hexdigest()


@pytest.mark.parametrize("domain", [d.name for d in domains.all_domains()])
def test_golden(domain):
    """Regenerate with ODTRTA_WRITE_GOLDEN=1 after bumping the domain version."""
    path = GOLDEN / f"{domain}.json"
    version = domains.get(domain).version
    if os.environ.get("ODTRTA_WRITE_GOLDEN"):
        ids = _golden_ids(domain)
        path.write_text(json.dumps({"version": version, "docs": {i: _digest(i) for i in ids}}, indent=1) + "\n")
    golden = json.loads(path.read_text())
    if golden["version"] != version:
        pytest.fail(f"{domain} is at version {version} but the golden file is for {golden['version']}: "
                    "regenerate it with ODTRTA_WRITE_GOLDEN=1")
    changed = [i for i, h in golden["docs"].items() if _digest(i) != h]
    assert not changed, (
        f"{len(changed)} {domain} documents changed without a version bump, e.g. {changed[0]}; "
        f"bump {domain}'s VERSION and regenerate the golden file"
    )


def test_every_cell_builds():
    space = CellSpace()
    for i, cell in enumerate(space.train + space.heldout_framing + space.heldout_level):
        doc = build(make_id(cell, seed64("every", i)))
        assert doc.answer()
