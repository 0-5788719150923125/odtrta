# The teacher

Status: design. Stage 0 is part of the first build; stage 1 waits until
stage 0 measurably falls short.

## What it controls

The unit of control is a **cell**: (domain, task, difficulty, view, framing).
A cell is narrow enough to say what a learner can and can't do, and coarse
enough to gather statistics. Real sources are cells too, ones the teacher
can only reweight.

## What it reads

The consumer reports, per example, the loss on each role span (answer,
slot values, framing), plus whether the answer was right. Correctness
doesn't need generation: under teacher forcing, the argmax at each answer
token is already computed in the training step, and "every answer token
matched" is an exact-match score with no extra forward pass. Answers that
aren't a token sequence (an image a task asked for) report loss only.

## What it optimizes

- **Learning progress, not loss.** Sample cells where accuracy is
  *changing*. Sampling where loss is highest gets stuck on cells the
  learner can't learn yet: an answer that needs more computation than the
  model has keeps a high loss forever. The RL curriculum work calls this
  the "noisy TV" trap; learning progress avoids it by construction.
- **Per unit of generation time.** Progress divided by what the cell costs
  to render ([modalities.md](modalities.md)).
- **Automatic difficulty.** Each scene's difficulty moves with the cell's
  accuracy, up when it's high and down when it collapses, with a deadband
  so it doesn't chatter.
- **A floor for everything.** Every enabled cell keeps a small sampling
  rate, so forgetting gets noticed and mastered skills get rehearsed.

## Gaps it measures

Each gap compares one learner on two sets of the same scenes, so it
measures something specific:

| Gap | Compares | Reads as |
|---|---|---|
| framing | seen vs held-out framings of the same task | memorizing the phrasing |
| view | seen vs held-out views | memorizing the presentation |
| modality | text view vs image (or audio) view of the same scenes | perception, not reasoning |
| difficulty | trained vs held-out difficulty range | computing vs memorizing the range |

When the framing gap is large, the teacher shifts toward new framings and
asks the consumer to mask framing tokens it has learned. That's
"downweight the language it's overfitting", with a measurement behind it.

## Stages

- **Stage 0:** a bandit over cells, scored by learning progress per second,
  with automatic difficulty. Nothing learned, cheap, easy to read.
- **Stage 1:** a learned teacher that predicts which cells will pay off from
  the learner's whole profile, including transfer (does progress on one cell
  predict progress on another?).
- **Stage 2:** a teacher that proposes new scenes rather than choosing among
  existing generators: which parameter regions, which compositions of
  domains. This is where unsupervised environment design points.

## Timing

Feedback arrives at least one batch late (trainers prefetch). That's
harmless for statistics smoothed over many examples. The teacher never
needs a gradient from the learner, only its reports, so it can run in
another process or on another machine.

## Next

- Stage 0 with the four gaps, reported as metrics a dashboard can chart.

## To judge

- How long a window learning progress is measured over: long enough to
  ignore noise, short enough to react.
- Whether held-out combinations stay hidden for a whole run or rotate.
