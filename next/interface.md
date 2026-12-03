# The interface

Status: design. Small on purpose: any trainer should be able to consume it.

## Two calls

- **`sample(n)`** returns `n` documents.
- **`report(reports)`** takes the learner's per-example results back.

Before sampling, a consumer declares what it accepts: input and output
modalities, the longest document it takes, and optionally which domains or
licenses to exclude. odtrta only samples cells it can serve.

## A document

- **parts** - an ordered list, each a modality (text, image, audio,
  video, action) and its raw content (a string, pixels, a waveform with
  its sample rate, frames, an action vector). Never tokens.
- **roles** - spans within the parts: framing, slot value, context view,
  answer. A consumer maps them onto its own tokens to weight or mask the
  loss.
- **messages** - optionally, the same parts grouped as chat turns, for
  consumers that train on chat formats.
- **id** - the cell, the domain version, and the seed. Together they
  rebuild the document exactly.
- **license** - the project's own for generated documents; the source's
  license for real ones.

## A report

Per document: its id, the loss on each role span, and whether the answer
was exactly right (see [teacher.md](teacher.md)). Reports are optional. A
consumer that sends none gets the default mix and fixed difficulty, which
is still a never-repeating dataset.

## Determinism

Every document is a pure function of (domain version, cell, seed). Results:

- **A run's record is small:** the versions, plus the seed stream's start.
  The data a run saw can be rebuilt without storing it.
- **A frozen snapshot is a list of ids.** Publishing one to the Hub means
  rendering that list into files (Parquet for text, WebDataset shards for
  media) for people who need fixed data. The dump is a build product.
- **A bug report is one id.**

## Ways to run it

- **In process** - an iterator inside the trainer's data workers.
- **As a service** - a separate process, or another machine, that
  trainers pull from and report to. Expensive renders live there, and one
  service can feed several learners, each with its own teacher.

## Versioning

Each domain carries its own version, bumped whenever its scenes, views or
answers could change. Changing one domain never invalidates documents from
the others. A run records the version of every domain it drew from, so a run
read against itself stays meaningful even when the library changes between
runs.

## Praxis

Praxis consumes it through one dataset type, opt-in as its own collection,
never mixed into its base collection: synthetic data in a mixture changes
every run that carries it. Its existing generators (`synthetic-tool-calling`,
`synthetic-print`) move here as odtrta's first arithmetic domain, and its
loss-driven mixture weighting becomes stage 0 of the teacher at cell
granularity.

## Next

- Pin the document and report shapes with arithmetic, code execution and
  charts.

## To judge

- Whether the service speaks plain HTTP or something lower-level.
