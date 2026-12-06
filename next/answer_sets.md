# Answer sets

Status: design. Nothing is built. Every document trains on one sampled
phrasing, as a one-hot target at each token.

## The idea

A scene doesn't determine one document. It determines a set: every
document its framing can produce, each with the probability the stream
would sample it. Today a document is one draw from that set, and the
learner is trained to reproduce that draw exactly, so a model that writes
"It's 82." where the draw said "The sum is 82." is penalized for a correct
reply. An answer set measures against the whole set, and can train on it
at once.

At each position of the sampled document, the target is the distribution
over next tokens among the members that share its prefix so far. Built as
a trie over the members' tokens, with each member's weight on its path,
the target at a node is its children's weights, normalized:

```
"It's 82."       .4
"That's 82."     .3
"The sum is 82." .3

root -> {It: .4, That: .3, The: .3} -> ... -> " 82": 1.0
```

The trie is what keeps this coherent. An average over members' tokens
would blend them into phrasing no member has. A trie conditions on the
prefix, so probability splits only where members diverge, and every
branch stays a whole member. The target's entropy at each position shows
where the document is open (phrasing) and where it's determined (a
computed value).

## Where the set comes from

Every random choice a framing makes goes through odtrta's own `Rng`, and
the framing draws from its own stream, apart from the scene's
(`generate.py`). So the set is `build()` itself, run under an `Rng` that
enumerates its choices instead of drawing them: the scene stays fixed,
each sequence of choices gives one member, and a member's weight is the
product of `1/n` over its `below(n)` calls, summed when two sequences give
the same text. No grammar compiler is needed, and nothing new is stored:
the set is a function of the id, like the document.

The set is always the document's own cell. Held-out framings never appear
in a training target, and instructions narrow the set by construction:
"only the number" leaves one reply.

Sizes for one arithmetic scene, enumerated exactly:

| framing | documents | entropy | the answer, given the question |
|---|---|---|---|
| `chat.*`, `tool.*` | 156 to 4,095 | 6 to 12 bits | 1, except `sentence`: 4 to 7 (2.0 to 2.8 bits) |
| `exercise.*` | 0.5 to 2.2 million | 18 to 21 bits | 1, after one of 6 labels |
| `statement.plain` | 3 to 4 | 1.6 to 2.0 bits | the whole document |

So in arithmetic as built, almost all of the set is in the question and
its scaffolding: phrasing, where the instruction sits, exercise numbers.
Praxis trains on those tokens (it masks only padding), so that is where a
one-hot target spends gradient on matching one draw.

The weights are the grammar's, not the language's: every choice is
uniform, so splitting one alternative into two reweights everything under
it. A set target teaches that distribution exactly, which has no meaning
of its own.

## What it changes, and what it doesn't

- **The optimum doesn't change.** A one-hot draw from the set is an
  unbiased sample of the set target, so both train toward the same thing:
  the stream's own distribution. What changes is the noise (the set target
  is the one-hot target's expectation, computed instead of sampled).
  odtrta never repeats a scene, so one-hot training learns the phrasing
  distribution only across scenes, one draw each; a set target gives every
  scene all of it.
- **Phrasing gets learned faster, which cuts both ways.** Most of the set's
  spread is in the scaffolding, so a set target mostly speeds up learning
  odtrta's own phrasing distribution. The framing gap reads memorized
  phrasing as a warning sign ([teacher.md](teacher.md)), and it should be
  watched closely under set targets.
- **The answer's targets don't change, today.** Values are computed, so
  wherever the set has one continuation the target is one-hot either way.
  Set targets differ only where members diverge, and in arithmetic that is
  phrasing. The effect on the answer is indirect: less of the model spent
  on matching draws.
- **Measurement gets a floor.** Loss against a set target bottoms out at
  the target's entropy, not zero, so it's reported as KL (cross-entropy
  minus that entropy) per role: zero means the role is learned exactly.
  **Set exact match** asks whether every argmax along the document is
  some member's next token, and the answer stops where it should.

Reports keep `correct` as it is, so the teacher's records and step 3's
calibration stay comparable; the set results are new fields.

## Where it pays off

**Measurement pays off first, and whatever the objective.** Set exact
match accepts any member, so a learner that answers "It's 82." where the
draw said "The sum is 82." scores as right. That needs no change to
training, and it's cheap.

As a training target, the answer side branches once tasks have more than
one correct answer that a program can list:

- a commutative calculator call (`3 + 4` and `4 + 3`)
- two values the instruction doesn't order
- unordered lists, and multi-part replies in any order
- in conversations ([chat.md](chat.md)), the phrasings of "the scene
  doesn't say" and of a clarifying question

One-hot draws don't teach wrong answers there: across documents they train
toward the same mixture of correct forms as the set target, only with more
noise. What changes the optimum is marginal likelihood, which asks only
that the members together get the probability and lets the learner settle
on one form. Whether answers want the mixture or the freedom to settle is
the first question under "To judge".

When the correct answers are too many to list (every program that passes
a test), the set is a check rather than a target, and that belongs with
reward-based training, not here.

## Testing it: odtrta alone

The clean test is a Praxis run where odtrta is all of the data
([interface.md](interface.md): exclusivity is an experiment). In a mixed
run, other sources write the same phrases ("The answer is"), so neither
the phrasing distribution the model learns nor the floor under its loss
belongs to odtrta. With odtrta alone, every training token has an exact
target distribution, and the run can be read against itself:

- **KL per role**, on training documents and held-out probes, read
  against zero rather than against another run.
- **Set exact match** against exact match on the answer alone: the gap
  is phrasing still unlearned.
- **Target entropy per position** against the model's own: framing
  positions should settle to the grammar's spread, slot and answer
  positions should go one-hot.

The same run answers two open questions. It is the cleanest form of step
4, since nothing outside odtrta moves the learner's statistics. And it
says whether the first `--gamma` run's missing arithmetic was the mix's
fault: with the whole model on arithmetic, a model that still can't add
points at the model's size or its encoder. (Praxis's runs are mostly
byte-latent, which see and write numbers one digit at a time; the first
`--gamma` run's tokenizer merged digits in pairs.)

It is an experiment, not a way to pretrain a language model. odtrta's
documents carry only what its programs and grammars know, so a model
trained on nothing else learns arithmetic and the grammars' phrasing, and
nothing a chat model needs from real text ([chat.md](chat.md)).

Comparing one-hot to set targets takes a second run that changes one key,
the way `--gamma` differs from `--alpha`. The set measurements cost
nothing to log on the first, one-hot run, so that run is both the
baseline and the first read of how far one-hot training gets on the set's
terms.

Lower KL per role under set targets is close to guaranteed (less noise,
same optimum), so it isn't the test. Set targets earn their place by what
the learner can do at the same token budget: answer exact match, the
framing gap, and how many documents it takes to learn each task's answers.

The comparison needs a third arm. If the point is to stop spending the
model on matching draws of the scaffolding, the cheapest way is to
down-weight framing tokens in the loss, through the role spans that
already exist. Set targets have to beat that, not only one-hot training.

## What has to be built

In odtrta:

- **The enumerating `Rng`**, and the set for a document as weighted
  members. Chat framings enumerate whole (thousands of members); exercises
  don't (millions per scene), so their walk keeps only the branches that
  agree with the sampled document so far, each one that splits off
  counted at its split.
- **In `adapters`:** the token trie along the sampled document, and
  per-position sparse targets (a few token ids and weights) aligned to its
  tokens. A member that splits off stops mattering after its split, so
  only the siblings at each branch point are rendered and tokenized, and
  only far enough to fix their first token (token boundaries shift with
  what comes before). Rendering and tokenizing whole members would cost
  thousands of tokenizations per document, at 150 documents a step. A
  byte-level consumer can use the character trie as it is.
- **Report fields** for KL per role and set exact match.

In Praxis (`../praxis/integrations/odtrta`):

- **A run with odtrta as the only source.** `--odtrta` adds odtrta beside
  whatever `--train-datasets` names (`base` by default), and no collection
  leaves it alone. Probes need validation data, so the `validation`
  collection stays; its `val_loss` then reads as text the model never
  trained on, not as a cost.
- **A sparse target channel**, carried by the packer like `doc_keys`,
  holding targets only where the set branches; every other position keeps
  its ordinary label, and the loss gathers the few extra logits.
- **Set targets as a training objective**, chosen in the run's config.

## Next

1. Set measurements on a one-hot run: the enumerating `Rng`, the token
   trie in `adapters`, KL per role and set exact match in reports.
2. Praxis: a run with odtrta as the only source.
3. Set targets as a training objective in Praxis, and the runs that change
   only that: one-hot, set targets, and one-hot with framing tokens
   down-weighted.
4. The first tasks whose answers branch: the commutative call and the
   unordered pair.

## To judge

- Set targets (every member at its weight), marginal likelihood
  (`-log` of the summed probability of the members: any member is fine,
  and the model may settle on one), or set targets on phrasing and
  marginal likelihood on answers with several correct forms. Only marginal
  likelihood trains toward something other than what one-hot draws do.
- How much to down-weight framing tokens in the third arm, and whether
  that alone does what set targets would.
- Whether `correct` ever moves to set exact match.
- How the walk prunes exercises.
- Where the cost of building sets is counted: the teacher prices odtrta's
  generation time per cell, but tokenizing every member happens in the
  consumer.
- Whether set targets replace one-hot targets outright once the
  comparison is in (same optimum, less noise), or stay a choice.
