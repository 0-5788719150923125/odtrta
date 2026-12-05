"""Helpers for consumers: documents to messages or text, role spans to
tokens, per-token results to a report. Plain Python, no tensor library and
no trainer assumed.

The usual path for a chat document:

    messages = to_messages(doc)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(rendered, return_offsets_mapping=True)
    roles = token_roles(rendered_spans(doc, rendered), enc["offset_mapping"])
    ... train step: per-token loss and argmax hits, aligned to target tokens ...
    stream.report([make_report(doc.id, roles[1:], losses, hits, end_hit)])

For a plain-text document use ``to_text(doc)`` and ``text_spans(doc)``.
"""

from __future__ import annotations

import json
from typing import Sequence

from odtrta.document import Document

# When a token overlaps spans of several roles, the first listed wins.
PRIORITY = ("answer", "call", "context", "slot")

# Roles the learner has to get exactly right for a document to count as
# answered: the answer, and any tool call made on the way to it.
SCORED = ("answer", "call")


def message_text(doc: Document, index: int) -> str:
    m = doc.messages[index]
    return "\n\n".join(doc.parts[i].content for i in m.parts)


def to_messages(doc: Document, tool_calls: str = "native") -> list[dict]:
    """Chat messages in the common Hugging Face shape.

    ``tool_calls="native"`` puts calls in a ``tool_calls`` field for chat
    templates that render them; ``"text"`` leaves the call as JSON text in
    the assistant's content, for templates that don't.
    """
    if doc.messages is None:
        raise ValueError(f"{doc.id} is not a chat document; use to_text()")
    out = []
    for i, m in enumerate(doc.messages):
        msg: dict = {"role": m.role, "content": message_text(doc, i)}
        if m.tool_call is not None and tool_calls == "native":
            msg["content"] = ""
            msg["tool_calls"] = [{"type": "function", "function": dict(m.tool_call)}]
        if m.name:
            msg["name"] = m.name
        out.append(msg)
    return out


def to_text(doc: Document) -> str:
    if doc.messages is not None:
        raise ValueError(f"{doc.id} is a chat document; use to_messages()")
    return "\n\n".join(p.content for p in doc.parts if p.modality == "text")


def text_spans(doc: Document) -> list[tuple[int, int, str]]:
    """Role spans in ``to_text(doc)`` coordinates."""
    out = []
    offset = 0
    for p in doc.parts:
        if p.modality != "text":
            continue
        out.extend((s.start + offset, s.end + offset, s.role) for s in p.spans)
        offset += len(p.content) + 2
    return out


def rendered_spans(doc: Document, rendered: str) -> list[tuple[int, int, str]]:
    """Role spans located in a rendered string (a chat template's output, or
    text with markers added around it). Each message's content, or the
    document's text, is found in order in ``rendered``; templates insert
    content verbatim, so this works without knowing the template.

    A tool call that a template lays out its own way (its own key order,
    its own markers) isn't found verbatim. Its argument values are, so those
    are located instead and carry the ``call`` role: the part of the call the
    learner has to work out."""
    if doc.messages is None:
        text = to_text(doc)
        at = rendered.find(text)
        if at < 0:
            raise ValueError(f"{doc.id}: document text not found in rendered string")
        return [(s + at, e + at, r) for s, e, r in text_spans(doc)]
    # Matched from the last message backward: the answer lives in the last
    # turn, and a template that drops a turn (some render no tool role) must
    # not let an earlier turn with the same text claim the answer's place.
    out = []
    limit = len(rendered)
    for i in range(len(doc.messages) - 1, -1, -1):
        m = doc.messages[i]
        content = message_text(doc, i)
        if not content:
            continue
        at = rendered.rfind(content, 0, limit)
        if at < 0:
            if m.tool_call is not None:
                limit = _call_arguments(m.tool_call, rendered, limit, out)
            continue
        limit = at
        offset = 0
        for pi in m.parts:
            p = doc.parts[pi]
            out.extend((s.start + at + offset, s.end + at + offset, s.role) for s in p.spans)
            offset += len(p.content) + 2
    return sorted(out)


def _call_arguments(call, rendered: str, limit: int, out: list) -> int:
    """Locate a tool call's argument values before ``limit``, last argument
    first; append their spans and return the new limit."""
    values = []
    for v in (call.get("arguments") or {}).values():
        values.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
    for v in reversed(values):
        if not v:
            continue
        at = rendered.rfind(v, 0, limit)
        if at < 0:
            return limit
        out.append((at, at + len(v), "call"))
        limit = at
    return limit


def token_roles(spans: Sequence[tuple[int, int, str]], offsets: Sequence[Sequence[int]]) -> list[str]:
    """A role per token from character spans and a tokenizer's offset
    mapping. Tokens outside every span, and special tokens with an empty
    offset, are framing."""
    rank = {r: i for i, r in enumerate(PRIORITY)}
    out = []
    for start, end in offsets:
        best = "framing"
        if end > start:
            for s, e, role in spans:
                if s < end and start < e and rank.get(role, 99) < rank.get(best, 99):
                    best = role
        out.append(best)
    return out


def make_report(
    doc_id: str,
    roles: Sequence[str],
    losses: Sequence[float],
    hits: Sequence[bool] | None = None,
    end_hit: bool | None = None,
) -> dict:
    """A report from per-token results aligned to target tokens.

    ``roles[i]`` is the role of target token i, ``losses[i]`` its loss and
    ``hits[i]`` whether the argmax at that position equals it.

    ``exact`` says, per scored role (``answer``, ``call``), whether every one
    of its tokens was hit. The document is ``correct`` when all of them are,
    and, when the answer ends its turn, ``end_hit``: whether the token that
    closes the turn was hit too. That is what greedy decoding would produce:
    a wrong tool call gets a wrong result back, and a learner that gets the
    digits right and keeps talking hasn't answered.
    """
    if len(roles) != len(losses) or (hits is not None and len(hits) != len(roles)):
        raise ValueError("roles, losses and hits must be aligned")
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for role, loss in zip(roles, losses):
        sums[role] = sums.get(role, 0.0) + float(loss)
        counts[role] = counts.get(role, 0) + 1
    report: dict = {
        "id": doc_id,
        "loss": {r: sums[r] / counts[r] for r in sums},
        "tokens": counts,
    }
    if hits is not None and counts.get("answer"):
        exact = {
            role: all(h for r, h in zip(roles, hits) if r == role)
            for role in SCORED
            if counts.get(role)
        }
        ok = all(exact.values())
        if end_hit is not None:
            ok = ok and bool(end_hit)
        report["exact"] = exact
        report["correct"] = ok
    return report


def dumps(doc: Document) -> str:
    """One JSON line for a document (for files and the wire)."""
    return json.dumps(doc.to_dict(), ensure_ascii=False)
