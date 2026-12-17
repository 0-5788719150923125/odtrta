# Domains

Status: arithmetic built (`odtrta/domains/arithmetic/`: add, sub, mul,
div, sqrt, pow, sum, product, max, next), and a real learner (Praxis) has
reported on its first five tasks. A domain gets built when the one before it passes its
learnability test, never in bulk.

## What a domain is

A folder with: one or more scene samplers (each taking a difficulty), the
tasks those scenes support, the views it adds (beyond shared ones), the
program that computes its answers, its optional dependencies, and two kinds
of test:

- **Oracle tests** - answers are right (checked against an independent
  computation where one exists).
- **View tests** - every view of a scene shows the same state (parse the
  table back out of the text, read the chart's data back out of the drawing
  code).

And one measurement before the next domain starts: **a small learner
improves on it,** and holds up on its held-out difficulty range and held-out
framings ([teacher.md](teacher.md)).

## Planned domains

| Domain | Scenes | Answers come from | Views |
|---|---|---|---|
| arithmetic | numbers and operations, with optional carry traces | Python | text, rendered text |
| code execution | small generated programs | the Python interpreter, sandboxed | code, text |
| charts and tables | small data tables | Python over the table | text table, chart image, plotting code, description |
| units and quantities | measurements and conversions | a unit library | text |
| dates and time | calendars, durations, time zones | the standard library | text, calendar image |
| algebra | expressions, equations | a symbolic solver | text, rendered math |
| geometry | points, shapes, constructions | exact geometry | text, diagram image, drawing code |
| mechanics | objects with masses, velocities, forces | a numerical simulator | text, diagram, video, trajectories |
| circuits | resistor and capacitor networks | a circuit solver | text, schematic image, netlist |
| shells and file systems | directory trees, commands | a sandboxed shell | terminal text |
| databases | small relational tables | SQLite | SQL, tables |
| networks | hosts, routes, firewalls | a graph library | text, configs, diagrams |
| logic and puzzles | constraint problems, grids | a solver | text, grid image |
| sound | tones, intervals, rhythms | signal synthesis | audio, notation, text |
| spatial scenes | objects in a room (CLEVR-like) | the scene graph | text, image, 3D render |
| knowledge ([knowledge.md](knowledge.md)) | subgraphs of entities and relations | queries over a pinned Wikidata extract | text, tables, tool calls |
| real sources | photographs, speech, prose | none: reweighted only | as published |

## Order

Arithmetic, then knowledge, then code execution, then charts. Knowledge
comes early because it is what chat and question answering at small scale
need most, and its tool framing is the ground for training from the
learner's own states ([knowledge.md](knowledge.md)). Code execution is text
that looks nothing like either, which tests the four-layer design. Charts
are the first scene with an image view. Everything after that is chosen by what the
learners' statistics show is missing.

## Next

- Arithmetic's learnability test, which is the Praxis run (roadmap steps 3
  and 4).
- Then knowledge, after multi-turn framings ([chat.md](chat.md)), which
  Praxis's `synthetic-print` (the model asks the question) also waits for.

## To judge

- Which sandbox runs generated code and shell commands safely, without
  making generation slow.
