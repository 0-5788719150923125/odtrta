# The interface

Status: built for text (`odtrta/stream.py`, `odtrta/adapters.py`), in
process. Small on purpose: any trainer should be able to consume it.

## Two calls

- **`sample(n)`** returns `n` training documents. `sample(n, split="eval")`
  returns held-out pairs for measuring the gaps; a consumer evaluates on
  them and never trains on them.
- **`report(reports)`** takes the learner's per-example results back.

Before sampling, a consumer declares what it accepts (`Accepts`):
modalities, whether it takes chat messages and tool calls, the longest
document it takes in characters, and which domains to include or exclude.
odtrta only samples cells it can serve.

```python
from odtrta import Stream, Accepts
stream = Stream(seed=0, teacher="factored", accepts=Accepts(max_chars=1024))
docs = stream.sample(32)
stream.report([{"id": d.id, "correct": True,
                "loss": {"answer": 0.12, "framing": 1.9},
                "tokens": {"answer": 3, "framing": 20}} for d in docs])
stream.metrics()       # exact match and sampled difficulty per task, gaps, frontier, counts: floats to log
stream.record()        # versions, seed, teacher, held-out sets: log it once
stream.state_dict()    # JSON-safe, for resuming a run
```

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

Per document, a plain dict: its `id`; `loss`, the mean per-token loss on
each role; `tokens`, the token count on each role; `exact`, whether every
token was the argmax, per scored role (`answer`, and `call` for a tool
call); and `correct`, whether all of them were and the answer stopped
where it should (see [teacher.md](teacher.md)). `odtrta.adapters` builds
one from per-token results: `rendered_spans` finds the role spans in
whatever string a chat template produced, `token_roles` maps them onto a
tokenizer's offsets, and `make_report` reduces per-token losses and hits.
A template that writes tool calls its own way (Praxis's does) doesn't
contain the call verbatim; its argument values are located instead, and
they are what the `call` role covers. Checked against the Praxis and
SmolLM2 tokenizers and templates: the answer tokens cover exactly the
answer in every one of a thousand documents, and with Praxis's template
the call tokens cover exactly the calculator expression in every tool
document.

Reports are optional. A consumer that sends none gets the default mix,
which is still a never-repeating dataset.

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

## Sources it doesn't generate

A teacher that sees only its own documents is steering part of a learner
whose capacity is shared with everything else in the mix. That argues for
odtrta seeing all of the data, but not for all of the data passing through
odtrta. Proxying public datasets (Hugging Face streaming, shuffling,
retries, formats, licenses) would rebuild the trainer's data loader inside a
generator, and Praxis already has one, with its own loss-driven weighting.

So the split is control, not data:

- **Real sources are cells the teacher can't generate for.** The consumer
  keeps loading them itself, and reports their loss per source in the same
  report call, keyed by a source name instead of a document id. The
  teacher models them alongside its own cells and returns a weight for each,
  which the consumer's loader may follow.
- **Bytes pass through odtrta only when odtrta changes them:** a real image
  used as a backdrop, a real table as a scene ([modalities.md](modalities.md)).
- **Exclusivity is an experiment, not an architecture.** The cleanest test
  of the teacher is a run where odtrta is all of the data, because nothing
  else moves the learner's statistics. That's a collection with odtrta as
  its only source, not a proxy.

## Praxis

**Status:** built, in `../praxis/integrations/odtrta` (its README has the
modes and the run plan). Every point below is done: the packer carries a
`doc_keys` channel and never splits a keyed document, the trainer exposes
per-token loss and hits on keyed tokens, tool calls go through Praxis's
own layout to a `calculator` tool, and roles map onto tokens through the
packer's own tokenization. Eval pairs are probed at validation by the
integration rather than through the validation loader. It is opt-in by a
flag (`--odtrta`), not a collection.

Praxis consumes it through one dataset type, opt-in as its own collection,
never mixed into its base collection: synthetic data in a mixture changes
every run that carries it. Its existing generators (`synthetic-tool-calling`,
`synthetic-print`) move here as odtrta's first arithmetic domain (the
calculator tool calls are the `tool` framing; `synthetic-print`'s
model-asks-first shape is not yet built), and its loss-driven mixture
weighting is one of the baselines the teacher has to beat
([teacher.md](teacher.md)).

odtrta provides everything on its side: documents as Hugging Face chat
messages or plain text, role spans located in the rendered template, and
reports built from per-token results. What Praxis has to change:

- **A dataset type** that wraps a `Stream`, emits its documents with the
  id in their metadata, and samples eval pairs into the validation loader.
- **Tool turns through Praxis's own format.** Praxis's chat template
  doesn't render a `tool` role, and its tool calls have their own layout
  (`tool_call_messages`). The dataset type maps odtrta's tool-call
  messages through it; `to_messages(doc, tool_calls="text")` is the
  fallback.
- **Per-document attribution.** Praxis packs documents into fixed rows and
  carries overflow into the next row, then keeps only the first document's
  metadata per row and reports the whole row's mean loss against it. The
  per-token metadata exists inside the packer; it needs to come out as a
  per-token document index, the way `task_type_ids` already does, so the
  trainer can split per-token loss by document.
- **Answers whole within a row.** A document split across rows can't be
  scored for exact match. odtrta documents are short; the packer should
  start a new row rather than split one, or the report skips split ones.
- **Answer spans, not assistant turns.** In most framings the answer is
  the whole assistant turn, but in sentence framings it is a value inside
  one ("The sum is 82."), and exact match on the whole sentence would
  punish a valid phrasing. Use the role spans, through the adapters.
- **A plain objective.** Exact match from teacher forcing needs ordinary
  next-token logits. Configurations that change that (byte-latent
  encoders, diffusion objectives, multi-token heads) report loss only.

## Next

- Several results per document, for conversations ([chat.md](chat.md)).

## To judge

- Whether the service speaks plain HTTP or something lower-level.
- Whether the teacher's weights for real sources are advice the consumer
  may ignore, or the consumer hands its mixture over entirely.
