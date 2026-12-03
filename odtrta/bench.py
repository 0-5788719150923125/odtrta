"""Generation speed, per domain, view and framing (``next/engineering.md``).

Every domain is benchmarked the same way: build documents from fresh ids
for each of its cells and report documents per second on one core.
"""

from __future__ import annotations

import time
from collections import defaultdict

from odtrta.generate import build, make_id
from odtrta.rng import seed64
from odtrta.space import CellSpace


def run(per_cell: int = 20, space: CellSpace | None = None) -> dict[str, float]:
    space = space or CellSpace()
    elapsed: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    total_t, total_n = 0.0, 0
    i = 0
    for cell in space.train:
        for _ in range(per_cell):
            i += 1
            doc_id = make_id(cell, seed64("bench", i))
            t0 = time.perf_counter()
            build(doc_id)
            dt = time.perf_counter() - t0
            for key in (f"domain/{cell.domain}", f"view/{cell.domain}.{cell.view}",
                        f"framing/{cell.framing}", f"task/{cell.domain}.{cell.task}"):
                elapsed[key] += dt
                counts[key] += 1
            total_t += dt
            total_n += 1
    out = {k: counts[k] / elapsed[k] for k in sorted(elapsed) if elapsed[k] > 0}
    out["all"] = total_n / total_t if total_t else 0.0
    return out
