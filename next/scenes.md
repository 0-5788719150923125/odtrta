# Scenes, views and tasks

Status: built on one domain (arithmetic, `odtrta/core.py`,
`odtrta/framing.py`). This is the core model the rest is built on.

## The four layers

Every example odtrta makes is built in four steps:

1. **Scene** - a world state, sampled by a domain at a difficulty: two
   numbers; a table of sales by month; a room with objects that have masses
   and positions; a directory tree; a circuit; a short Python program. No
   text and no pixels, just the state.
2. **View** - one way of showing a scene: as text, a table, a picture,
   a sound, code, a sequence of frames. A sales table has at least four
   views: the table as text, a bar chart image, the plotting code that draws
   it, and a sentence describing it.
3. **Task** - something asked of the scene, with an answer computed from the
   scene's state: which month sold most, the total, what the program prints,
   where the ball lands. A task can also ask for a view instead of an answer
   ("draw the chart for this table", "write the code for this picture"), so
   translating between views comes free.
4. **Framing** - how the views and the task become one training document:
   a question and answer, a chat turn, a caption, an instruction, a passage
   of interleaved text and images, a bare statement.

Each layer is independent of the others, so variety multiplies: a new view
shows up in every task that scene supports, and a new framing applies to
every domain.

A framing is named `<base>.<format>`. The base is the document's shape
(`chat`, `tool`, `exercise`, `statement`); the format is the answer's form
(`plain`, `words`, `sentence`, `json`), and every format but `plain` comes
with an instruction asking for it ([chat.md](chat.md)). Base and format are
the framing's features, which is how a held-out combination still gets a
prediction ([teacher.md](teacher.md)).

Each layer draws from its own keyed random stream: the scene's is keyed by
the scene kind, difficulty and seed, so every task, view and framing of
that kind sees the same scene for the same seed ([engineering.md](engineering.md)).

## Ground truth: real programs, not a hand-built ontology

The world has to be internally consistent, but hand-building one
consistent knowledge base (the OpenCog route) is how these projects stall:
it never covers enough, and every addition can contradict something already
in it.

What avoids that: **answers come from running real programs over the
scene's state** - an interpreter, a symbolic solver, a unit library, a
numerical simulator, a sandboxed shell, a database. Consistency then
holds at two levels without anyone maintaining it:

- **Within an example:** every view and every answer comes from one scene,
  so they can't contradict each other.
- **Across examples:** each domain's program is correct by construction, so
  there's no global ontology to keep consistent.

Encyclopedic facts are the weak spot, because there's no program to run,
only a lookup (Wikidata is the large, maintained one that exists). Ordinary
text already teaches facts, so they come last.

## The main risk: memorizing the phrasing

The computation is the easy part. Variety on the surface is the hard part.
Give a model a domain with four phrasings and it learns the four phrasings;
endless fresh numbers inside one template still let it memorize the
template. Defenses, in order of strength:

- **The layers multiply variety:** many views times many framings
  times shared phrasing pools.
- **Slot values come from maintained corpora** (names, places, objects,
  real tables), never hand-typed lists.
- **Language models grow the phrasing pools offline:** pools get
  generated, reviewed and versioned like any other code, and live
  generation never calls a model. That keeps sampling cheap, deterministic
  and correct, because the answer never passes through a model.
- **Framings are grammars, not lists.** A framing expands a small
  probabilistic grammar (clause order, synonyms, optional context, the
  answer's own sentence around the computed value), so a few dozen rules
  give thousands of surface forms, and every rule can be read and tested.
  The pools above fill its terminals.
- **Held-out combinations measure it:** some (task, view, framing)
  combinations never appear in training, so failing them shows up as a
  measured gap, not a guess ([teacher.md](teacher.md)).
- **Per-token roles:** odtrta built every document, so it knows which
  tokens are framing, which are slot values, and which are the answer. A
  consumer can stop training on framing it has already learned.

## Why not a Markov chain

A Markov chain trained on a corpus is tempting for variety, and wrong
everywhere it could be used. For answers it is out by rule: its output is
a statistical guess, not a computation, and it can phrase a correct value
into a sentence that says something else ("not 42"). For the framing around
an answer it is locally fluent and globally incoherent, and a small learner
would spend capacity learning the chain's noise. For context that only has
to be text (distractor prose ahead of a question), real passages from a
maintained corpus are free, licensed and better. A grammar gives the same
variety with every output checkable.

## Scenes that move

A scene with dynamics (a simulator stepping) gives three more kinds of
task: *what happens next* (predict a later state's view), *what happened*
(infer the cause from before and after), and, with actions, *what happens
if I do this*. The last one is a world model in the literal sense, and it's
the bridge to running a scene as an interactive environment rather than a
stream of examples ([modalities.md](modalities.md)).

## Difficulty

Every scene sampler takes one difficulty value and decides for itself what
it means: digits, operands, objects, nesting depth, program length,
simulation steps. The teacher moves it ([teacher.md](teacher.md)), never a
person, per run.

## Next

- Test the interfaces on a second, unlike domain (code execution) before
  writing a third.
- Multi-turn framings that chain tasks over one scene ([chat.md](chat.md)).
- Decide how framings declare which view types they can hold, once there
  is a view that isn't text.

## To judge

- Is "framing" a separate layer or a kind of view? It stays separate while
  one framing can hold views of several modalities.
- How much phrasing variety is enough: measured by the held-out framing gap,
  but the first threshold is a judgment call.
