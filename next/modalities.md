# Modalities

Status: design. Every modality is in the foundation; only text gets built
first.

## What the Cauldron shows

HuggingFaceM4/the_cauldron collects 50 vision-language training sets (the
Idefics2 finetuning mix) in one shared format: images plus user and
assistant turns. About ten of them came out of a program, not a camera:

- **CLEVR, CLEVR-Math** - rendered 3D scenes of objects, with questions
  generated from the scene graph and answers computed by executing a
  program on it.
- **RAVEN** - procedurally generated visual reasoning puzzles (Raven's
  progressive matrices).
- **FigureQA, DVQA, PlotQA, MapQA** - charts and maps drawn from data,
  with questions answered from that data.
- **GeomVerse** - procedural geometry problems.
- **rendered_text** - text rendered into images.
- **WebSight** - HTML rendered by a browser into screenshots.

CLEVR is exactly this project's architecture: scene, views, task, computed
answer. So a fifth of a leading vision-language mix already depends on
generators, and each one was run once, frozen and uploaded. odtrta keeps
them running, and gives every scene more than one view.

## Why it has to be in the foundation

Retrofitting is what's expensive. If the document format holds only text,
or a scene knows how to print itself, then adding images later means
rewriting every domain. Two foundation decisions make a new modality just
another set of views:

1. **A document is a list of typed parts** (text, image, audio, video,
   action), each with its role spans. Never a string.
2. **Scenes have no modality.** Only views do.

Everything else (the renderers themselves) can come later, one at a time.

## The modalities

| Modality | Cheap ways to render it | Examples |
|---|---|---|
| text | string formatting | equations, prose, tables, logs, code |
| image | vector drawing, plotting, rasterizing, a headless browser, a small 3D renderer | charts, geometry, diagrams, rendered text, screenshots, CLEVR-like scenes |
| audio | synthesis from parameters, text to speech | tones and intervals, rhythms, spoken numbers, the sound of a simulated event |
| video | a simulator's frames | motion, collisions, a chart building up over time |
| action | a scene that accepts input | (observation, action, next observation) trajectories; later, live environments |

Tables, graphs and trees are views, not modalities: each renders as text,
an image, or code.

## Grounding across views

Because every view comes from one scene, odtrta can measure where a learner
is failing:

- **Reasoning or perception?** Ask the same task of the same scenes as a text
  table and as a chart image. If the answers are right from text and
  wrong from the image, the bottleneck is perception, not reasoning. The
  teacher reads that gap and generates for it.
- **Learning to see from what it already knows.** A learner that already
  answers from text views can be given image views of the same scenes.
  The pairing teaches it what the picture means. This is a hypothesis
  worth testing early, because if it holds, text-first training builds
  perception cheaply.

## Cost

Rendering costs very different amounts: a text view is microseconds, an
image milliseconds, a video seconds. Three consequences:

- **The teacher scores learning per unit of generation time,** not per
  example, so expensive views earn their cost.
- **Renders are cached** by (scene hash, view, view version).
- **Rolling pools for expensive views:** keep a pool of rendered
  examples, reuse it with replacement, and retire and replace items at a
  steady rate. That's the honest middle ground between frozen and fully
  live. The rate is set by cost, not by hand.

## The gap between rendered and real

Models trained on clean renders learn the renderer: CLEVR-trained models
don't transfer to photographs. Robotics found the fix (domain randomization:
vary lighting, textures, noise, fonts and backgrounds widely enough that
the real world looks like one more variation), and it applies here: views
take a style parameter, and real images (photographs, scans) can serve as
backdrops and textures, carrying their licenses.

## Real sources

Some things no generator makes well: photographs, natural speech, human
prose. Real datasets join as **sources**: domains the teacher can only
reweight, not generate. The Cauldron itself could be one. Every real
example carries its license, and a consumer can filter by license.
Generated examples are the project's own, with no third-party terms.

## Consumers

odtrta emits raw media (pixels, waveforms, frames) and never tokens. Every
consumer encodes them its own way. A consumer declares which modalities it
accepts as input and as output; odtrta only samples tasks it can serve,
and shows a scene through whatever views that consumer accepts. A text-only
learner gets the chart as a table; the image view waits for one that sees.

Praxis takes text (and bytes) today, with no image encoder. The first image
test needs a consumer that takes images, so a small open vision-language
model serves as the reference.

## Next

- The typed-part document format, with role spans, in [interface.md](interface.md).
- Charts as the first scene with an image view: table text, image and code.

## To judge

- Whether audio comes before video, or both wait for a consumer.
- How far the 3D renderer goes before it becomes its own project.
