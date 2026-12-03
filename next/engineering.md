# Engineering

Status: the RNG spec, packaging and benchmark are built. Python for the
proof of concept and probably well beyond it.

## Where the time goes

Measured on one core of the development machine, unoptimized Python:

| Work | Rate per core | What sets it |
|---|---|---|
| text document (arithmetic, hash-based RNG, one framing) | ~200,000 / s | Python glue |
| a fresh Python interpreter per program (no sandbox yet) | ~120 / s | process start |
| a small bar chart through matplotlib to PNG | ~30 / s | matplotlib |

Full arithmetic documents (grammar expansion, keyed streams, spans and
all) build at about 16,000 a second per core (`odtrta bench`).

A Praxis-sized model trains on tens of thousands of tokens a second, a few
hundred short documents. Text domains have two to three orders of
magnitude to spare in pure Python. The expensive cases are code execution
and rendering, and neither is spent in odtrta's own code: rewriting the glue
in Rust leaves matplotlib exactly as slow. What speeds those up:

- **A long-lived sandbox** that runs many programs (a fork server, or a
  WebAssembly runtime) instead of a new process per program.
- **Cheaper renderers** - drawing a bar chart straight to a raster is far
  cheaper than going through a plotting library built for people.
- **Parallel workers and the service** ([interface.md](interface.md)) -
  rendering is embarrassingly parallel.
- **Rolling pools** for views that stay expensive
  ([modalities.md](modalities.md)).

So pure Python is not the risk it looks like. The parts that could
eventually want native code are the ones that run per document regardless
of domain: the RNG, assembling framings, and the teacher's bookkeeping once
there are many cells and many learners on one service. Those stay small and
behind narrow interfaces, so they can move to Rust (through PyO3, built
with maturin) without touching a domain. Domains stay Python: their oracles
are Python libraries (SymPy, SQLite, unit libraries, simulators), and
Python is what contributors write.

The rule: **every domain ships a benchmark** (documents per second per core
for each view), and generation has a budget - a small fraction of the
consumer's step time. Native code is written when a benchmark misses the
budget, never before.

## Determinism

"Every document rebuilds from its id" is a promise about the RNG and the
environment, not only about the code.

- **odtrta owns its RNG.** Python's `random` is not a spec: how `randint`,
  `choice` and `shuffle` turn bits into values is an implementation detail
  that has changed between versions, and NumPy doesn't promise its
  `Generator` methods across versions either. odtrta uses a counter-based
  generator, keyed BLAKE2b over a block counter (spec `odtrta-rng-1`,
  written out in `odtrta/rng.py`, with test vectors rederived from the
  spec text), and its own documented way of turning words into ranges,
  choices and shuffles. That is small
  enough to write in any language bit for bit, which is what keeps a later
  Rust port from silently changing every document.
- **Each layer draws from its own keyed stream.** The scene's stream is
  keyed by (domain version, task, difficulty, seed); the framing's by the
  framing and the seed; the view's likewise. Changing the framing then
  leaves the scene untouched, which is exactly what the framing and view
  gaps need: the same scenes under a different presentation
  ([teacher.md](teacher.md)). A single shared stream would make every
  layer shift whenever any layer draws one more number.
- **Numbers become text one way.** Formatting floats, rounding and number
  words go through odtrta's own functions, never through locale or a
  library's default repr.
- **Output never changes silently.** Each domain has a golden file of
  document hashes (`tests/golden/`); a change that alters any document
  fails the tests until the domain's version is bumped.
- **The environment is part of the id.** Text built from odtrta's own code
  rebuilds byte for byte anywhere. Anything that passes through a third
  party (a SymPy printer, a font rasterizer, a plotting library) is only
  reproducible within the same pinned versions, so a domain's version
  covers its dependency pins, and the byte-for-byte test for media views
  holds within a locked environment. Across environments the guarantee is
  that the scene and the answer match.

## Packaging

- **One package, extras per domain.** `pip install odtrta` gets the core
  and the text domains with no heavy dependencies; `odtrta[charts]`,
  `odtrta[algebra]` and the like pull in each domain's own. `pyproject.toml`
  with a standard build backend; a Rust extension, if one ever comes,
  switches the backend to maturin and ships wheels.
- **Private until the test passes.** While odtrta is private, Praxis
  installs it from the local path (`pip install -e ../odtrta`) or a git URL.
  PyPI is public by nature, so uploading waits until the project goes
  public. When it does: GitHub Actions with PyPI trusted publishing (no
  stored tokens), building on a version tag.
- **The package version is not a domain version.** A release can bump
  several domains or none; runs record domain versions
  ([interface.md](interface.md)).

## Process model

In process for the proof of concept: odtrta is an iterator inside the
trainer's data workers, and reports come back as plain function calls.
The service (a separate process or machine) comes when rendering costs
force it ([roadmap.md](roadmap.md)). Designing for it now means only that
documents and reports are plain data that serialize without pickling.

## Next

- The long-lived sandbox, when code execution starts.
- A release workflow (trusted publishing), when the project goes public.

## To judge

- The generation budget as a fraction of step time.
- Whether the package name is free on PyPI, before anything public uses it.
