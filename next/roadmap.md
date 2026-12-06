# Roadmap

What gets built, in order. Each step has a test it must pass before the next
one starts. The design behind each is in its note.

## Proof of concept

Steps 1 and 2 are built and their tests pass. Step 3's Praxis side is built
(`../praxis/integrations/odtrta`), a run has logged reports, and the
teacher passes step 3 on them. Step 4 is next.

Steps 1 to 4 answer one question: does steering generation by the
learner's statistics beat not steering? One domain with a spread of tasks
is enough to answer it, so code execution waits until after the answer.

1. **Core and arithmetic** ([engineering.md](engineering.md),
   [scenes.md](scenes.md), [interface.md](interface.md),
   [domains.md](domains.md)) - the RNG spec with test vectors; scene,
   view, task and framing interfaces with a keyed stream per layer;
   typed-part documents with ids; framings as small grammars; arithmetic
   with a handful of tasks that differ in learnability, absorbing Praxis's
   generators; `pyproject.toml`. Test: a document rebuilt from its id
   matches byte for byte; changing a framing leaves the scene unchanged;
   oracle and view tests pass; the benchmark runs. **Built.**
2. **Stage 0 teacher** ([teacher.md](teacher.md)) - the factored learner
   model, Thompson sampling over expected progress per second, floors, the
   gaps as metrics. Test, before any GPU: against a simulated learner with
   known structure (a few hidden skills shared across tasks, views and
   framings, plus some interactions the model can't represent; one task
   learnable, one slow, one never), it recovers the shared skills, finds
   each task's difficulty frontier, and leaves the impossible task at its
   floor. **Built**; the simulator beats every baseline
   ([teacher.md](teacher.md)).
3. **Praxis reports** ([interface.md](interface.md)) - Praxis's side: the
   dataset type, a per-token document index, answers whole within a row,
   reports per document, logged. One run on a fixed mix with odtrta as the
   only source. Test (`odtrta calibrate`): predicting each result before
   learning from it, the teacher does at least as well as a running
   average per cell, and its factored part alone beats a running average
   per task. If not, the teacher has nothing to steer with; fix the model
   before step 4. **Passed** on a `--gamma` run's reports, after the model
   gained per-cell records ([teacher.md](teacher.md)).
4. **The steering comparison** - fixed, loss, progress and factored
   teachers ([teacher.md](teacher.md)), at the same token budget and
   learner seed. Test: the factored teacher beats the best of the others
   on held-out difficulty and held-out framings. If the model holds on
   trained framings but fails held-out ones, fix the phrasing before
   anything else.

## After

5. **Answer sets** ([answer_sets.md](answer_sets.md)) - each document's
   whole set of phrasings as its target, and a Praxis run with odtrta as
   its only source. Test: the set measurements (KL per role, set exact
   match) log on a one-hot run first; then, at the same token budget, set
   targets beat both one-hot training and one-hot with framing tokens
   down-weighted on answer exact match, the framing gap, or documents to
   learn each task, without losing on the others.
6. **Conversations** ([chat.md](chat.md)) - a multi-turn framing over
   arithmetic scenes (follow-ups, unanswerable questions), with one
   result per answer in reports. Test: Praxis's held-out multi-turn
   accuracy rises without its own chat evaluations falling.
7. **Knowledge** ([knowledge.md](knowledge.md)) - Wikidata as a pinned
   knowledge base, questions computed by query, in context, through a
   tool, and closed book. Test: the in-context and tool framings are
   learned on held-out phrasings, and the direction gap (a fact's trained
   direction against its held-out reverse) is measured and shrinks as more
   relations are trained both ways.
8. **Training from the learner's own states** - the learner writes its
   own tool calls in the training loop, and odtrta labels the next turn
   from wherever it ends up ([knowledge.md](knowledge.md)). Test:
   at the same budget, bad calls get caught and fixed more often than with
   documents written ahead of time.
9. **Code execution** - generated programs, run in a long-lived sandbox.
   Test: the same interfaces serve it unchanged; if they don't, fix them
   now, while only a few domains depend on them.
10. **Charts** ([modalities.md](modalities.md)) - the first image view,
   with a small vision-language model as the reference consumer. Test: the
   modality gap is measurable, and shrinks when image views of scenes the
   learner already answers from text are added.
11. **Real sources as cells** ([interface.md](interface.md)) - Praxis
   reports its other sources by name and the teacher weights them. Test:
   the mixed run is no worse on those sources than Praxis's own loss
   weighting.
12. **The service** - odtrta as its own process, rolling pools for
   expensive views.
13. **Snapshots** - a revision rendered to files for the Hub.
14. **Public release** - PyPI through trusted publishing
   ([engineering.md](engineering.md)), once the project stops being
   private.

After that: domains in the order the learners' statistics ask for them,
the stage 1 teacher once several runs have reported, then scenes with
dynamics and actions.
