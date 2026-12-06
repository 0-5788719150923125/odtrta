# Knowledge

Status: design. Nothing is built. The domain waits for conversations
([chat.md](chat.md)), and the on-policy loop waits for the domain.

## The idea

A program adds computation but no knowledge of the world: whatever a
learner comes to know about the world has to be somewhere it can reach. A
learner that explores doesn't escape that, but exploring changes where the
knowledge sits and what the learner has to do with it. Here the world is a
knowledge base, the learner asks it questions, and every answer is
computed by running a query. Three things follow:

- **Knowledge arrives only as answers.** The learner never reads the
  knowledge base. It reads questions phrased by a grammar and is trained
  on the answers a query computes, so facts enter through the targets
  alone. That is closed-book question answering (Roberts et al., 2020)
  with a program writing both sides.
- **Every fact can be asked every way.** A model trained on "A is B"
  mostly can't answer "B is A" (the reversal curse, Berglund et al.,
  2023), and facts seen in only one phrasing are stored but can't be drawn
  out by questions (Allen-Zhu and Li, *Physics of Language Models*, part
  3). Text states a fact the way its author happened to; a query can ask
  it in every direction and phrasing, and hold some out to test whether
  the learner can rearrange what it knows.
- **The learner can look things up instead of storing them.** With the
  knowledge base as a tool, facts stay outside the model and what it
  learns is asking and using the reply. That suits small models: a
  retrieval-augmented model can match much larger ones on knowledge-heavy
  text (RETRO, Borgeaud et al., 2022). In Praxis's first run, a small model
  learned to call the calculator and use its result long before it could
  compute anything itself.

All of it keeps odtrta's rules: answers come from a program (a query),
slot values (entity and relation names) from a maintained corpus, and
phrasing from grammars.

## The knowledge base

Wikidata: maintained, structured, and CC0, so documents built from it
carry no license burden. An extract (entities above a popularity
threshold, a few dozen relations, English labels) is tens of megabytes,
pinned on the Hub by revision and hash ([content.md](content.md)); the
pin is part of the domain's version, so every id still rebuilds its
document. The extraction script lives in git.

Wikidata is open-world: a fact it lacks may still be true. So a question
it can't settle gets "the knowledge base doesn't say", never "no". Only
facts it states, and their direct consequences (a person born in 1950 was
not born in 1960), are answered.

## Scenes, tasks and difficulty

A scene is a small subgraph around a sampled entity: the entity, the
facts about it, and the entities they reach.

| Task | Asks | Answer |
|---|---|---|
| lookup | Where was X born? | the object of one fact |
| inverse | Who was born in Y? | the subjects, often several (an answer set, [answer_sets.md](answer_sets.md)) |
| two hops | Where was the director of Z born? | a chain of two facts |
| compare | Which is older, X or W? | computed from two facts |
| count | How many films did X direct? | counted over facts |
| unanswerable | a relation the scene lacks | "the knowledge base doesn't say" |

Difficulty is the number of hops and how rare the entities are: a fact
about a famous city comes up often, one about a minor actor rarely, and
the rare ones are where storing and looking up should part ways.

## Three framings over the same facts

- **In context:** the scene's facts are given in the conversation (as
  triples, or a short generated paragraph), then the question. Reading
  what is in front of the learner, with real facts.
- **Tool:** the learner writes a query (a small call such as
  `kb.lookup("X", "place of birth")`, not SPARQL), the knowledge base
  answers, and the learner answers from the result. The call counts
  toward exact match, as the calculator's does.
- **Closed book:** the question alone. The learner answers from what it
  has stored, which it can only have stored from earlier documents about
  the same facts.

The same fact under all three measures reading against looking up against
storing. Closed book is the one that needs facts to recur: odtrta never
repeats a scene, but it draws the same entities again, and the teacher can
steer which facts come back and how often.

## Gaps it measures

Besides the framing and difficulty gaps ([teacher.md](teacher.md)):

| Gap | Compares | Reads as |
|---|---|---|
| direction | trained direction of a fact vs the held-out reverse | the reversal curse |
| composition | two-hop questions over facts trained only one hop at a time | whether stored facts can be chained |
| storage | closed book vs tool on the same facts | what the model stored vs what it can find |

The direction gap is the test of the claim above: it should shrink as more
relations are trained in both directions, if asking every way teaches the
model to store facts in a form it can rearrange.

## Training from the learner's own states

In every domain so far, documents are written ahead of time: in the tool
framing the program, not the learner, decides what to ask. The learner
deciding takes generation in the training loop, and odtrta has what makes
that sound.

DAgger (Ross, Gordon and Bagnell, 2011) trains a learner on the states it
reaches itself, labeled by an expert that can say what to do from any
state. odtrta is that expert: it holds the scene, so it can compute the
right next turn after any transcript, not just after its own sample
answer.

- The learner writes its own query, sampled from the model. The query
  runs against the knowledge base and its real result comes back.
- odtrta computes the right next turn from there. After a good query, the
  answer. After a wrong one, the right recovery: ask again correctly, or
  say the result doesn't answer the question. After a call that doesn't
  parse, a correct call.
- The learner trains on the expert's turns, given its own earlier ones.

Scheduled sampling (Bengio et al., 2015) and on-policy distillation
(Agarwal et al., 2024) are the same shape: inputs from the learner, targets
from data or an expert. Reports then also score recovery: how often a bad
call gets caught and fixed, against offline documents at the same budget.

The interface grows one call: the stream continues a document from a
transcript, returning the expert's next turn. The consumer has to generate
during training, which Praxis's trainer does not do today; a share of each
batch would be rollouts.

Further out are methods where the learner explores in its own reasoning
and the data only judges it: Quiet-STaR (Zelikman et al., 2024) rewards
free-form reasoning before each token by how well it predicts the real
next token, and Reinforcement Pre-Training (2025) treats next-token
prediction as a task with a checkable answer. Those need reinforcement
learning in the trainer, and they come after the expert loop works.

## What it isn't

Exploring doesn't create knowledge: everything the learner can come to
know is in the knowledge base. Inputs of pure noise don't help either: they
carry no information, so a model learns to ignore them unless it needs them
to explain variation in its targets, and variety in what it thinks comes
from sampling and a reward for useful variety, not from noise. What this
domain changes is the interface between the learner and the world:
knowledge through answers to questions asked every way, and through tools,
instead of through the order in which some text happened to state it.

## Next

1. The extract and the domain: scenes, the six tasks, the in-context and
   closed-book framings, the direction and composition held-out sets.
2. The tool framing over the knowledge base, and the storage gap.
3. Continuing a document from a transcript, in `Stream` and the
   adapters; then rollouts in Praxis's trainer.

## To judge

- Which relations and how many entities the first extract takes, and the
  popularity threshold.
- How facts recur for closed book: a fixed pool of facts the teacher
  revisits, or recurrence left to entity sampling.
- Whether "I don't know" is ever a computed closed-book answer (odtrta
  knows which facts a run has shown; whether the learner stored them is
  another matter).
- The query language: a few fixed calls, or a small structured language
  the learner composes.
- What share of a batch is rollouts, and whether rollouts are greedy or
  sampled.
