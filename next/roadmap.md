# Roadmap

What gets built, in order. Each step has a test it must pass before the next
one starts. The design behind each is in its note.

1. **The four layers and the document format** ([scenes.md](scenes.md),
   [interface.md](interface.md)) - scene, view, task and framing
   interfaces; typed-part documents with role spans; ids that rebuild a
   document exactly. Test: a document rebuilt from its id matches byte for
   byte.
2. **Arithmetic** ([domains.md](domains.md)) - absorbing Praxis's
   generators. Test: oracle and view tests pass.
3. **Code execution** - generated programs, run in a sandbox. Test: the same
   interfaces serve it unchanged; if they don't, fix them now, while only
   two domains depend on them.
4. **Stage 0 teacher** ([teacher.md](teacher.md)) - learning-progress
   bandit, automatic difficulty, the framing and difficulty gaps as
   metrics.
5. **The Praxis run** - one opt-in collection, small weight, reports wired
   back. Test: accuracy climbs with difficulty, and holds on held-out
   difficulty and held-out framings. If it holds on what it trained on but
   fails held-out framings, fix the phrasing before adding domains.
6. **Charts** ([modalities.md](modalities.md)) - the first image view,
   with a small vision-language model as the reference consumer. Test: the
   modality gap is measurable, and shrinks when image views of scenes the
   learner already answers from text are added.
7. **The service** - odtrta as its own process, rolling pools for
   expensive views.
8. **Snapshots** - a revision rendered to files for the Hub.

After that: domains in the order the learners' statistics ask for them,
the stage 1 teacher once stage 0 measurably falls short, then scenes with
dynamics and actions.
