# odtrta

_One dataset to rule them all._

---

**Status:** private, design stage. Nothing runs yet. [next/](next/) is the project for now, and [next/roadmap.md](next/roadmap.md) is the order it gets built in.

---

## description

odtrta is a dataset that is a program. It doesn't ship a frozen dump. It generates examples while a model trains: it samples a small world (a few numbers, a chart's data, a room of objects, a directory tree, a circuit), shows it in one or more modalities (text, an image, audio, code, video frames), asks a question about it, and computes the answer by running a real program over that world: an interpreter, a solver, a simulator, a shell. No answer is ever written by hand or by a language model.

It listens to the model it feeds. The trainer reports how it is doing on each kind of example, and odtrta makes more of what the model is learning right now, and less of what it has mastered or can't reach yet. And it keeps changing. New domains, views and phrasings arrive as versioned revisions, never as one upload that nobody touches again.

The first consumer is [Praxis](https://github.com/0-5788719150923125/praxis). The interface assumes no trainer, tokenizer or architecture.

<details>

<summary>design</summary>

Each part of the design has its own note in [next/](next/):

- [The living dataset](next/living_dataset.md) - why a dataset should be a program, what exists already, and what doesn't.
- [Scenes, views and tasks](next/scenes.md) - the core model: a world state, the ways it can be shown, the questions asked of it, and where the answers come from.
- [Modalities](next/modalities.md) - text, image, audio, video and action from the foundation up, and what the Cauldron says about where procedural data already sits.
- [The teacher](next/teacher.md) - how the trainer's statistics decide what gets generated next.
- [The interface](next/interface.md) - what a consumer gets, what it reports back, and how a run records exactly what it saw.
- [Domains](next/domains.md) - the planned domains, each with the program that computes its answers.
- [Roadmap](next/roadmap.md) - what gets built, in order.

</details>

<details>

<summary>layout</summary>

Planned, not yet built:

- **`odtrta/`** - the package: scenes, views, tasks, framings, the teacher and the sampler, each a registry.
- **`odtrta/domains/`** - one folder per domain, each with its own optional dependencies.
- **`tests/`** - every domain's oracle tests (its answers are right) and its renderer tests (every view shows the same scene).
- **`docs/`** - generated from the registries; never edited by hand.
- **[`next/`](next/)** - design notes and the [roadmap](next/roadmap.md).

</details>

<details open>

<summary>won't do</summary>

- answers written by a model
- a frozen dump as the source of truth

</details>
