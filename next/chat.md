# Chat, instructions and pretraining

Status: design. Arithmetic already ships the first piece (answer formats
with instructions); the rest is planned. Nothing here changes the rule that
answers are computed.

## Where it fits

odtrta can't teach a model to chat on its own. Open-ended conversation,
opinion, advice and creative writing have no program that computes the
right reply, so they stay with real sources: human-written chat and prose,
which the teacher can weight but not generate ([interface.md](interface.md)).

What odtrta can teach is the set of skills under chat that small models
visibly lack, because each has an answer a program can check:

- **Doing what the instruction says about form:** in words, as JSON, in
  one sentence, only the number.
- **Keeping track of a conversation:** what "that" and "the other one"
  refer to, what was said three turns ago.
- **Answering from what's in front of it:** a table or passage shown
  earlier, rather than whatever it half-remembers.
- **Knowing when it can't answer:** a question the context doesn't
  determine, and saying so instead of guessing.

Human data teaches the voice; odtrta teaches the parts that can be wrong.

## Pretraining

The plain-text framings (`statement`, `exercise`) are ordinary documents.
Next-token loss on every token is the standard objective, and nothing more
is needed to use them: they read like a textbook in which every statement is
true. The role spans are an option, not a requirement. A consumer can leave
the loss uniform, or weight answer tokens up and framing down once the
framing gap shows the phrasing has been learned ([teacher.md](teacher.md)).

The risk is style, not truth: generated documents are short and alike, so
they belong in a mix as a minority, with the framing gap watching for
memorized phrasing.

## Instruction following

The answer-format layer is an instruction-following generator. Every format
other than `plain` puts an instruction in the question and computes the
answer in the form it asks for, so compliance is exact match and correct by
construction: the IFEval idea of verifiable instructions, used for training
instead of only for evaluation. Held-out framings measure whether it
composes: `exercise.words` never appears in training, though `exercise` and
`words` both do.

The constraint families are domain-independent, so each one added applies
to every domain:

- answer form: digits, words, JSON with a named key, a sentence (built)
- length and shape: one word, a list, a numbered list, both values in a
  given order
- persistence: a system message that sets the format for every later
  turn ("always answer in JSON")
- multi-part: several answers in one reply, each checkable

## Conversations

A multi-turn framing asks several tasks of one scene, and every turn's
answer is computed from the scene and the turns before it:

- **Follow-ups:** "and their product?", "now add 5 to that", "what were
  the two numbers again?"
- **Context first, question later:** the table or passage arrives in one
  turn and the question several turns on, so the answer has to be
  retrieved from the conversation.
- **Unanswerable questions:** the scene doesn't determine the answer
  (the third number of a pair, a column the table doesn't have), and the
  computed reply says so and why. Calibrated honesty is something scraped
  chat data can't supply and a program can.
- **Clarifying questions:** an ambiguous request ("the bigger one", with
  three candidates), where the right reply is a question.
- **Corrections:** the user asserts a wrong value; the reply computes the
  right one and says what was wrong.

Real prose fits the same mold once there is content to draw from
([content.md](content.md)): a passage from a maintained corpus is the
scene, and the tasks are ones a program can answer over it (quote the
second sentence, count the mentions of a name, say which paragraph says
something).

## What the design has to grow

- **Several answers per document.** A conversation has an answer per turn,
  so reports carry one result per answer span, and the learner model gets
  an observation per (task, turn position).
- **Tasks over tasks.** A follow-up's answer depends on an earlier answer,
  so a multi-turn framing chains tasks over one scene instead of asking
  one.
- **Turns not to train on.** A correction needs a wrong value in the
  conversation, and the learner must not be trained to produce it. That's
  a role the consumer masks, and the reason roles exist.

## Next

- After the proof of concept: a multi-turn framing over arithmetic scenes
  (follow-ups and unanswerable questions), and reports with one result per
  answer.
- The length, persistence and multi-part instruction families.

## To judge

- How large a share of a Praxis mix odtrta's chat framings should take
  before they start to flatten its voice (measured by Praxis's own chat
  evaluations, not by odtrta's).
- Whether "I can't answer that" is phrased by the framing grammar, or is a
  structured answer that a format renders.
