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

### Not odtrta alone

A language model can't be pretrained on odtrta alone, and no change to how
replies are synthesized fixes that. A program creates unlimited fresh
computation but no knowledge of the world, and most of what a good reply
to an open question needs is knowledge and convention. It has to come
from real text.

The routes that look like synthesis all come back to the corpus:

- **Next-token distributions retrieved from a corpus** (a vector index, a
  suffix array, a trie or radix tree over continuations) are an n-gram or
  unbounded-n-gram model of it (Infini-gram), or a kNN-LM. Trained on as
  soft targets, they are the corpus: at long contexts the match is unique
  and the target is the corpus's own next token, and at short ones it is a
  smoothed copy. That is proxying, not synthesis.
- **Text generated from a model of a corpus** (a Markov chain, a trie walk)
  carries no more about the corpus than the corpus does (the data
  processing inequality), and usually much less.
- **Text written by a language model** (TinyStories, Phi's textbooks) works
  because that model learned from real text, and it breaks the rule that
  no answer is written by a model.

What only programs add is what a corpus lacks: answers that are right by
construction, fresh instances without end, and control over difficulty.
Letting the learner explore, asking questions and using the answers,
changes where knowledge sits and how it arrives, not whether it has to
come from somewhere ([knowledge.md](knowledge.md)). A
run with odtrta as the only source is still worth doing, as an experiment
([answer_sets.md](answer_sets.md)): it isolates what the programs teach. It
won't produce a model that chats.

### Real text as scenes

The way real language enters odtrta without giving up computed answers is
as a scene: a passage or a table from a maintained corpus
([content.md](content.md)), with questions a program answers over it.

- **Extractive questions:** the answer is a span of the passage, found by
  the program that wrote the question (quote the sentence that names a
  date; which paragraph mentions a person).
- **Tables:** questions answered by running a query over the table (SQL
  over a Wikipedia table: the largest value, the row that matches, a sum
  over a column).
- **Counting and locating:** how many times a name appears, what comes
  after a phrase.
- **Cloze:** a span removed from the passage, to be filled back in.
- **Unanswerable:** a question the passage doesn't settle, and a reply
  that says so.

The learner reads real prose and tables and answers questions about them,
and every answer is computed. A knowledge base is the same idea with
facts in place of passages, asked about in every direction, in context,
through a tool, or closed book ([knowledge.md](knowledge.md)). Of everything here, it does the most for
question answering at small scale: it is "answering from what's in front
of it" with real text in front of it.

### All data through odtrta

"Every source passes through odtrta" has two meanings. As control, it is
planned: real sources report to the teacher by name and it weights them
([interface.md](interface.md), roadmap step 11), while their documents
never pass through odtrta. As serving, with odtrta handing out the real
sources' documents, it reverses the rule that real datasets are never
proxied, and makes odtrta a data loader responsible for every source's
licensing and availability. That is a choice to make on its merits, not
something answer sets or retrieval should bring in under another name.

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

Real prose and tables fit the same mold once there is content to draw from
(see "Real text as scenes", above): the passage arrives in one turn and the
questions over it in the turns that follow.

## What the design has to grow

- **Several answers per document.** A conversation has an answer per turn,
  so reports carry one result per answer span, and the learner model gets
  an observation per (task, turn position).
- **Tasks over tasks.** A follow-up's answer depends on an earlier answer,
  so a multi-turn framing chains tasks over one scene instead of asking
  one.
- **Every correct reply, not one.** Phrasings, clarifying questions and
  "the scene doesn't say" each have many correct forms. Exact match
  against one drawn form scores the others as wrong; set exact match
  accepts any of them, and the whole set can be the training target
  ([answer_sets.md](answer_sets.md)).
- **Turns not to train on.** A correction needs a wrong value in the
  conversation, and the learner must not be trained to produce it. That's
  a role the consumer masks, and the reason roles exist.

## Next

- After the proof of concept: a multi-turn framing over arithmetic scenes
  (follow-ups and unanswerable questions), and reports with one result per
  answer.
- The length, persistence and multi-part instruction families.
- The first real-text domains: tables with questions answered by query, on
  pinned content ([content.md](content.md)), and Wikidata as a knowledge
  base ([knowledge.md](knowledge.md)).

## To judge

- How large a share of a Praxis mix odtrta's chat framings should take
  before they start to flatten its voice (measured by Praxis's own chat
  evaluations, not by odtrta's).
- Whether "I can't answer that" is phrased by the framing grammar, or is a
  structured answer that a format renders.
- Whether odtrta ever serves real sources' documents (reversing "never
  proxied"), or only steers them.
- Which corpus the first real-text domain draws from, and under what
  license.
