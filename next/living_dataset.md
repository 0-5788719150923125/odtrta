# The living dataset

Status: founding note. The why; the design is in the notes it links to.

## The idea

Most training datasets are artifacts: collected once, cleaned, uploaded,
never touched again. That's fine for prose, and wrong for anything with a
rule behind it. A physics dataset doesn't need to *store* "a 2 kg ball
dropped from 5 m hits the ground at 9.9 m/s". It needs the scenario, a
simulator, and ways to show it. Draw the inputs at train time, compute the
answer, render it.

So the dataset is code, and it gets new revisions the way software does. Its
scope is a world model: arithmetic, units, physics, chemistry, code, shells
and file systems, networks, databases, dates, logic, everyday reasoning, in
every modality a learner might take in (text, images, audio, video, actions).
And it listens: it takes statistics from the model it is training and
changes what it produces.

## Why small models need it

The math data that exists is built for finetuning and RL on large models:
small sets of long, step-by-step solutions. A tiny model that learns
continually memorizes those before it learns the computation. A generator
fixes both problems:

- **It never repeats an example**, so there's nothing to memorize except the
  rule. (The rule's *template* can still be memorized; that's the main
  design risk, covered in [scenes.md](scenes.md).)
- **It controls how fine the steps are.** It can show the trace a small
  model can follow (column addition with explicit carries) or no trace,
  and change it as the model improves.

## What exists, and what doesn't

The pieces have each been done:

- **Procedural generators:** DeepMind's `mathematics_dataset`, bAbI, CLRS,
  CLEVR, RAVEN, FigureQA, DVQA, Reasoning Gym. Each covers one narrow domain,
  and almost all are used as frozen dumps or as RL environments for large
  models. About ten of the fifty sets in HuggingFaceM4/the_cauldron came
  from a generator like this, and every one of them was frozen
  ([modalities.md](modalities.md)).
- **Teachers that adapt to the student, in RL:** Teacher-Student Curriculum
  Learning, learning-progress curricula, Prioritized Level Replay, and
  unsupervised environment design (PAIRED, ACCEL, POET). There the teacher
  produces environments, not training data.
- **Adaptive mixtures for language-model pretraining:** DoReMi, online data
  mixing, Skill-it. They reweight fixed datasets but can't make new examples.

What nobody runs is the combination: a **maintained, multi-domain,
multimodal generator for pretraining, where the student's statistics steer
what gets generated**, not just how fixed sources are weighted. A
reweighter can only resample data it already has. A generator makes new
items exactly where the learner needs them.

Infrastructure is part of why. Hugging Face has moved away from datasets
that execute code, so the Hub rewards frozen dumps. odtrta publishes dumps
too ([interface.md](interface.md)), but only as build products.

## Revisions are the point

- A revision is a commit. Every domain carries its own version, and every
  run records the versions and the exact mix it trained on.
- Domains get added as the learners' statistics show what's missing.
- A frozen snapshot of any revision can be rebuilt exactly from its list of
  seeds.

## Next

The design: [scenes.md](scenes.md), [modalities.md](modalities.md),
[teacher.md](teacher.md), [interface.md](interface.md),
[domains.md](domains.md), [chat.md](chat.md), [content.md](content.md),
[engineering.md](engineering.md). The order: [roadmap.md](roadmap.md).
