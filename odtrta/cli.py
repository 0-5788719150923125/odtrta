"""Command line: look at documents, rebuild one, benchmark, simulate.

    odtrta sample -n 5             a few training documents, as text
    odtrta sample -n 5 --json      the same as JSON lines
    odtrta rebuild ID              the document an id names
    odtrta info                    cells, held-out sets, phrasing variety
    odtrta bench                   documents per second per core
    odtrta simulate                every teacher on simulated learners
    odtrta calibrate REPORTS       the step 3 test over a log of reports
"""

from __future__ import annotations

import argparse
import json
import sys

from odtrta import adapters
from odtrta.document import Document


def _show(doc: Document) -> str:
    lines = [f"# {doc.id}" + (f"  [{doc.split}]" if doc.split != "train" else "")]
    if doc.messages is not None:
        for i, m in enumerate(doc.messages):
            label = m.role + (" (tool call)" if m.tool_call else "")
            lines.append(f"{label}: {adapters.message_text(doc, i)}")
    else:
        lines.append(adapters.to_text(doc))
    lines.append(f"  answer: {doc.answer()!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="odtrta", description="A dataset that is a program.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="print documents")
    s.add_argument("-n", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", choices=("train", "eval"), default="train")
    s.add_argument("--teacher", default="fixed")
    s.add_argument("--json", action="store_true")

    r = sub.add_parser("rebuild", help="rebuild a document from its id")
    r.add_argument("id")
    r.add_argument("--json", action="store_true")

    sub.add_parser("info", help="cells, held-out sets and phrasing variety")

    b = sub.add_parser("bench", help="generation speed")
    b.add_argument("--per-cell", type=int, default=20)

    m = sub.add_parser("simulate", help="compare teachers on simulated learners")
    m.add_argument("--documents", type=int, default=8000)
    m.add_argument("--seeds", type=int, default=3)

    c = sub.add_parser("calibrate", help="does the teacher's model predict the learner? (step 3)")
    c.add_argument("reports", help="JSON lines of reports, in the order they arrived")
    c.add_argument("--from-step", type=int, default=0, help="score only results from this step on")

    args = ap.parse_args(argv)

    if args.cmd == "sample":
        from odtrta.stream import Stream

        stream = Stream(seed=args.seed, teacher=args.teacher)
        for doc in stream.sample(args.n, split=args.split):
            print(adapters.dumps(doc) if args.json else _show(doc) + "\n")
        return 0

    if args.cmd == "rebuild":
        from odtrta.generate import build

        doc = build(args.id)
        print(doc.to_json() if args.json else _show(doc))
        return 0

    if args.cmd == "info":
        from odtrta import domains
        from odtrta.space import CellSpace

        space = CellSpace()
        print(f"cells: {len(space.train)} train, {len(space.heldout_framing)} held-out framing, "
              f"{len(space.heldout_level)} held-out difficulty")
        for d in domains.all_domains():
            g = d.grammar()
            print(f"\n{d.name}@{d.version}: tasks {', '.join(d.tasks)}; views {', '.join(d.views)}")
            print(f"  held out: framings {', '.join(d.holdout.framings)}; levels {list(d.holdout.levels)}")
            for t in d.tasks:
                print(f"  {t}: {g.count('ask.' + t)} question forms, {g.count('say.' + t)} answer sentences, "
                      f"{g.count('state.' + t)} statements")
        return 0

    if args.cmd == "bench":
        from odtrta.bench import run

        for k, v in run(args.per_cell).items():
            print(f"{k:32s} {v:12,.0f} docs/s")
        return 0

    if args.cmd == "simulate":
        from odtrta.simulate import compare

        res = compare(documents=args.documents, seeds=tuple(range(args.seeds)))
        cols = ["train", "heldout_level", "heldout_framing", "mean"]
        print(f"{'teacher':10s} " + " ".join(f"{c:>16s}" for c in cols))
        for name, row in res.items():
            print(f"{name:10s} " + " ".join(f"{row[c]:16.3f}" for c in cols))
        return 0

    if args.cmd == "calibrate":
        from odtrta.calibrate import replay

        with open(args.reports) as f:
            res = replay(f, start_step=args.from_step)
        n = int(res.pop("count"))
        if not n:
            print("no training reports with exact match to score")
            return 1
        print(f"mean log loss over {n:,} results (lower is better)")
        for name, v in sorted(res.items(), key=lambda kv: kv[1]):
            print(f"  {name:14s} {v:.4f}")
        print(f"advantage over cell_average: {res['cell_average'] - res['factored']:+.4f}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
