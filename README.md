# odtrta

_One dataset to rule them all._

---

**Status:** proof of concept, public on GitHub (not yet on PyPI). The core, the arithmetic domain and the first teacher are built, tested against simulated learners, and checked against a real learner's reports (Praxis); the steering comparison in Praxis is next. [next/roadmap.md](next/roadmap.md) is the order things get built in.

---

## description

odtrta is a dataset that is a program. It doesn't ship a frozen dump. It generates examples while a model trains: it samples a small world (a few numbers, a chart's data, a room of objects, a directory tree, a circuit), shows it in one or more modalities (text, an image, audio, code, video frames), asks a question about it, and computes the answer by running a real program over that world: an interpreter, a solver, a simulator, a shell. No answer is ever written by hand or by a language model.

It listens to the model it feeds. The trainer reports how it is doing on each kind of example, and odtrta makes more of what the model is learning right now, and less of what it has mastered or can't reach yet. And it keeps changing. New domains, views and phrasings arrive as versioned revisions, never as one upload that nobody touches again.

The first consumer is [Praxis](https://github.com/0-5788719150923125/praxis). The interface assumes no trainer, tokenizer or architecture.

<details open>

<summary>usage</summary>

```sh
pip install -e .            # no dependencies; Python 3.11+
pip install -e '.[dev]'     # plus pytest
```

```python
from odtrta import Stream, Accepts

stream = Stream(seed=0, teacher="factored", accepts=Accepts(max_chars=1024))
docs = stream.sample(32)                   # training documents
probes = stream.sample(16, split="eval")   # held-out pairs: evaluate, never train
stream.report([{"id": d.id, "correct": True,
                "loss": {"answer": 0.12}, "tokens": {"answer": 3}} for d in docs])
stream.metrics()                           # exact match and difficulty per task, gaps, teacher state
```

`odtrta.adapters` turns documents into Hugging Face chat messages or plain text, finds the role spans in whatever a chat template renders, maps them onto a tokenizer's offsets, and builds reports from per-token losses ([next/interface.md](next/interface.md)).

```sh
odtrta sample -n 5          # look at documents
odtrta rebuild <id>         # any document, rebuilt from its id
odtrta info                 # cells, held-out sets, phrasing variety
odtrta bench                # documents per second per core
odtrta simulate             # every teacher against simulated learners
odtrta calibrate REPORTS    # does the teacher predict a logged run's results? (step 3)
```

</details>

<details>

<summary>design</summary>

Each part of the design has its own note in [next/](next/):

- [The living dataset](next/living_dataset.md) - why a dataset should be a program, what exists already, and what doesn't.
- [Scenes, views and tasks](next/scenes.md) - the core model: a world state, the ways it can be shown, the questions asked of it, and where the answers come from.
- [Modalities](next/modalities.md) - text, image, audio, video and action from the foundation up, and what the Cauldron says about where procedural data already sits.
- [The teacher](next/teacher.md) - how the trainer's statistics decide what gets generated next.
- [The interface](next/interface.md) - what a consumer gets, what it reports back, and how a run records exactly what it saw.
- [Domains](next/domains.md) - the planned domains, each with the program that computes its answers.
- [Chat, instructions and pretraining](next/chat.md) - what odtrta can teach a chat model, and what it can't.
- [Knowledge](next/knowledge.md) - a knowledge base as the world: questions computed by query, asked every way, in context, through a tool or closed book, and training from the learner's own states.
- [Answer sets](next/answer_sets.md) - scoring and training against every phrasing a scene allows, tested by a run with odtrta as the only data.
- [Content](next/content.md) - where phrasing, corpora and real passages are stored.
- [Engineering](next/engineering.md) - where generation time goes, determinism, packaging, and when native code is worth it.
- [Roadmap](next/roadmap.md) - what gets built, in order.

</details>

<details>

<summary>layout</summary>

- **`odtrta/`** - the package: the RNG (`rng.py`), documents and ids, grammars, the four layers (`core.py`, `framing.py`), the consumer interface (`stream.py`, `adapters.py`), the cell space, the simulated learner, the prediction test (`calibrate.py`) and the benchmark.
- **`odtrta/teacher/`** - the factored teacher and the baselines it has to beat.
- **`odtrta/domains/`** - one folder per domain: its code and its phrasing grammar.
- **`tests/`** - RNG vectors, rebuild and golden tests, every domain's oracle and view tests, the teachers against simulated learners.
- **[`next/`](next/)** - design notes and the [roadmap](next/roadmap.md).

Planned: `docs/`, generated from the registries and never edited by hand.

</details>

<details open>

<summary>won't do</summary>

- answers written by a model
- a frozen dump as the source of truth

</details>
