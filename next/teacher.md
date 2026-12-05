# The teacher

Status: stage 0 built (`odtrta/teacher/`), with the three baselines below,
passing the simulated-learner test (roadmap step 2) and the prediction test
on a Praxis run's logged reports (step 3). Steering has not yet been
compared on a real learner (step 4). Stage 1 starts once there are logged
reports from more than one run.

## What it controls

The unit of control is a **cell**: (domain, task, difficulty, view,
framing). Cells multiply fast: two domains with ten tasks, ten difficulty
levels, three views and twenty framings make 12,000, and a small run can't
gather enough results to estimate each one on its own.

Collapsing them to (domain, task) arms is what Praxis's loss weighting
already does per dataset, and a teacher at that granularity adds little.
The answer is to **model the cells, not count them**. The cells form a
grid, and how a learner does across that grid is far from arbitrary: a
learner that can add six-digit numbers from a sentence can mostly add them
from a table. A model with a few shared parameters per task, view, framing
and difficulty level can describe all 12,000 cells, and every result
teaches it something about every cell that shares a coordinate.

Real sources are cells too, with only a source coordinate, ones the teacher
can only reweight ([interface.md](interface.md)).

## What it reads

The consumer reports, per example, the loss on each role span (answer,
slot values, framing), plus whether the answer was right. Correctness
doesn't need generation: under teacher forcing, the argmax at each answer
token is already computed in the training step, and "every answer token
matched" is an exact-match score with no extra forward pass. It is exactly
what greedy decoding would produce, provided the token that ends the answer
(end of turn, end of document) counts as an answer token; without it, a
learner that gets the digits right and keeps talking scores as correct.
Answers that aren't a token sequence (an image a task asked for) report
loss only.

A document with a tool call counts as answered only if the call was right
too: under greedy decoding a wrong call gets a wrong result back, and
copying a result into the answer is easy. Without the call, a learner that
can copy scores as one that can compute.

Both signals feed the model. Exact match is what the teacher cares about,
but a binary result near 0% or 100% says little; the answer's loss says how
close a wrong answer was, so it carries more per report.

## The learner model

The shape comes from item response theory, the psychometrics that scores
standardized tests: the chance a learner gets an item right depends on the
learner's ability and the item's difficulty, and both are estimated from the
same answers. Here the items are cells:

- **Each cell gets a loading and a difficulty,** built from its
  coordinates: a learned vector per task, per view, per framing rule, plus
  a term that rises with the difficulty value. Nothing is stored per cell.
  With rank *r*, the parameters grow with the sum of the coordinates' sizes
  times *r*, never with their product.
- **The learner has an ability vector** that drifts during the run. The
  chance of getting a cell right is a logistic function of the ability
  against the cell's loading and difficulty.
- **Framings are made of grammar rules** ([scenes.md](scenes.md)), and a
  framing's vector is the sum of its rules' vectors. A framing never seen
  in training still gets a prediction, from the rules it shares with seen
  ones.
- **Clusters fall out instead of being declared.** Cells whose loadings
  point the same way behave alike, and reading the vectors shows which
  tasks, views and framings the learner treats as the same skill. Bucketing
  cells by hand would fix that grouping in advance; the model learns it.
- **Each cell's own record sits on top.** A fading count of the cell's
  results, with the factored model's prediction as its prior, worth *m*
  results. A cell with few results gets the model's prediction; one with
  many gets its own.
- **What the prior is worth is learned.** Several values of *m* each
  predict every result before it's counted, and the teacher uses whichever
  has predicted best lately. Where the factored model fits and results per
  cell are few, *m* grows; where the model misses something and results
  are plentiful, *m* shrinks and the cells speak for themselves.

The record is there because the factored model alone falls short on a real
learner. On a Praxis run's logged reports it predicted barely better than
a per-task average, and far worse than a running count per cell. Two
reasons. Interactions it can't represent: a calculator makes difficulty
almost irrelevant, but the difficulty term is shared by every framing. And
plenty of results: a run that trains on 150 odtrta documents a step gives
each of 840 cells a result every few steps, so the cells aren't sparse.
The factored part earns its keep where they are: early in a run, in a
large cell space, and for cells never trained on (held-out framings and
levels), which have no record at all.

Two problems with simpler teachers go away:

- **Difficulty no longer hides progress.** An automatic difficulty
  controller holds accuracy in a band, so on a task the learner is mastering,
  accuracy stays flat while difficulty climbs, and progress measured as a
  change in accuracy reads zero exactly where learning is fastest. The
  model separates ability from difficulty, so ability rises while accuracy
  holds.
- **Difficulty is chosen, not controlled.** It's a coordinate like any
  other: the model says where on each task's difficulty axis the learner's
  frontier sits, and the teacher samples there. No separate controller,
  no deadband.

The model is a few thousand parameters and a few numbers per cell, updated
online from reports, on a CPU, in the same process as the sampler or the
service.

## What it chooses

- **Expected progress per second.** For each candidate cell, how fast its
  accuracy is rising, at the steep part of the logistic curve. Two
  estimates, blended by the same weights as the prediction: the model's
  (the drift in ability along the cell's loading) and the cell's own (the
  gap between a fast and a slow average of its results, the
  Teacher-Student Curriculum Learning signal at the finest grain). That's
  divided by what the cell costs to render ([modalities.md](modalities.md)).
  Sampling where loss is highest instead gets stuck on cells the learner
  can't learn yet (the "noisy TV" trap from the RL curriculum work); a
  cell with no drift along its loading has no expected progress, however
  high its loss.
- **Thompson sampling over the model's uncertainty,** so cells the model
  knows little about get tried in proportion to how promising they might
  be.
- **A floor for everything.** Every enabled region keeps a small sampling
  rate, so forgetting gets noticed, mastered skills get rehearsed, and a
  model that's wrong about a region finds out.

This is close to how the intelligent tutoring systems work picks the next
exercise for a student (knowledge tracing, and bandits that follow learning
progress through a graph of activities, such as ZPDES); odtrta's learner is
a network instead of a child, and its exercises are generated instead of
drawn from a fixed bank.

## Gaps it measures

Each gap compares one learner on two sets of the same scenes, so it
measures something specific:

| Gap | Compares | Reads as |
|---|---|---|
| framing | seen vs held-out framings of the same task | memorizing the phrasing |
| view | seen vs held-out views | memorizing the presentation |
| modality | text view vs image (or audio) view of the same scenes | perception, not reasoning |
| difficulty | trained vs held-out difficulty range | computing vs memorizing the range |

The gaps are measured directly, on real results, and the model is checked
against them: its prediction for a held-out framing is its claim about how
well the rules transfer, and the measured gap is the test of that claim.

When the framing gap is large, the teacher shifts toward new framings and
asks the consumer to mask framing tokens it has learned. That's
"downweight the language it's overfitting", with a measurement behind it.

## Across runs

Ability belongs to one run; the cells' vectors describe the cells. Once
several runs have reported, the cell vectors from earlier runs become the
prior for a new one (in testing terms, a calibrated item bank), and only the
ability starts fresh. So odtrta's teacher gets better the more it is used,
and a new learner is steered sensibly from its first batches.

The ability trajectory is a by-product worth having: a profile of what one
run learned and when, on the same axes as every other run, whatever its
architecture.

## Stages

- **Stage 0:** the factored learner model, updated online, with Thompson
  sampling over expected progress per second. Starts from no prior.
- **Stage 1:** priors from earlier runs, and a richer learner model if the
  factored one falls short on logged reports: a sequence model over the
  learner's report history, the way deep knowledge tracing replaced the
  logistic models in tutoring.
- **Stage 2:** a teacher that proposes new scenes rather than choosing among
  existing generators: which parameter regions, which compositions of
  domains. This is where unsupervised environment design points.

## Proving it helps

Two tests, the first of which needs no steering at all.

**Does the model predict?** Every training result is predicted before
anything learns from it, by the teacher and by two running averages: per
task, and per cell. The teacher has to be at least as good as the per-cell
count, and its factored part alone (`prior`) better than the per-task
average, or the coordinates carry no structure for the cells that have no
record. `odtrta.calibrate` runs the test live (Praxis logs it every few
steps) and over a log of reports (`odtrta calibrate reports.jsonl`), so
models can be compared without a GPU. On the Praxis run's reports, scored
from step 6,000 (mean log loss, lower is better):

| Predictor | Log loss |
|---|---|
| per-task average | 0.685 |
| factored model alone | 0.670 |
| teacher (factored model plus each cell's record) | 0.452 |
| per-cell average | 0.451 |

The per-task average is too weak a bar: any model that tells the tool
framing from the others beats it.

**Does steering help?** Accuracy climbing during a run proves nothing: a
fixed generator makes accuracy climb too. So every test of steering is a
comparison at the same token budget and the same learner seed:

1. **Fixed** - every training cell equally often.
2. **Loss** - tasks weighted by their answer-span loss, standardized
   across tasks so no temperature needs tuning. This is the correct form
   of what Praxis does per dataset (Praxis weights by a whole row's loss);
   if it wins, Praxis adopts it.
3. **Progress** - tasks weighted by absolute learning progress, the gap
   between a fast and a slow average of each task's score (the
   Teacher-Student Curriculum Learning bandit). The best simple method,
   and the one the factored teacher really has to beat.
4. **Factored stage 0.**

The per-task baselines sample uniformly within a task: every difficulty,
view and framing alike. Choosing those is the factored teacher's claim.

Scored on held-out difficulty and held-out framings. Arithmetic alone
carries this test: it has tasks a small model learns quickly (comparison,
addition with few digits), slowly (long addition with carries), and not at
all (multiplying long numbers without a trace), which is the spread a
teacher is supposed to exploit.

## The simulated learner

`odtrta/simulate.py` stands in for a learner: hidden skills shared across
tasks, a cost per difficulty level, view and framing feature, a quirk per
(task, framing) pair the model can't represent, memorization of framings
it sees often, and the interaction the real learner showed: in the tool
framing, a level costs a seventh of what it costs elsewhere. Practice helps
most at the frontier, so the simulator has the zone-of-proximal-development
assumption built in: it tests that the machinery works, not that the
hypothesis holds.

Mean accuracy over training, held-out difficulty and held-out framing
cells, three learners each (`odtrta simulate`):

| Documents | fixed | loss | progress | factored |
|---|---|---|---|---|
| 3,000 | 0.58 | 0.49 | 0.60 | 0.66 |
| 8,000 | 0.74 | 0.69 | 0.75 | 0.79 |

Loss weighting does worst, as predicted: long multiplication keeps a high
loss forever, and loss weighting keeps feeding it. The factored teacher
places each task's frontier within one level of the truth after 150
batches, leaves the out-of-reach cells at their floor, and trusts its prior
on the simulator (where the model fits and results per cell are few) but
not on a learner whose cells are arbitrary (`tests/test_teacher.py`).

## Timing

Feedback arrives at least one batch late (trainers prefetch). That's
harmless for a model updated over many reports. The teacher never needs a
gradient from the learner, only its reports, so it can run in another
process or on another machine.

## Next

- The four-way comparison above, on arithmetic in Praxis.
- The prediction test on held-out cells, which have no record: the probes'
  predicted accuracy against their measured accuracy.
- Several results per document, for conversations ([chat.md](chat.md)).

## To judge

- The rank *r* (4 for now), and whether it grows with the number of
  domains.
- The constants chosen by judgment, not measurement: the floor (5%), the
  frontier weight KAPPA (0.5), the moving-average rates that define
  ability's velocity and a cell's progress, how fast a cell's record fades
  (0.99 per result), and the candidates for the prior's worth (1, 4, 16 and
  64 results). The offline test on real reports is where they get
  measured; `odtrta calibrate` replays a run in about a minute.
- How fast ability is allowed to drift: fast enough to follow the learner,
  slow enough not to chase noise.
- How ability and difficulty are pinned to a scale (the difficulty value
  being ordered helps; the model may still need a few anchored cells).
- Whether held-out combinations stay hidden for a whole run or rotate.
