from odtrta.adapters import make_report, rendered_spans, text_spans, to_messages, to_text, token_roles
from odtrta.document import Cell
from odtrta.generate import build, make_id


def chat_doc(framing="chat.sentence"):
    return build(make_id(Cell("arithmetic", "add", 3, "digits", framing), 11))


def fake_template(messages):
    return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)


def char_offsets(text):
    return [(i, i + 1) for i in range(len(text))]


def test_messages_and_rendered_spans():
    doc = chat_doc()
    msgs = to_messages(doc)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    rendered = fake_template(msgs)
    spans = rendered_spans(doc, rendered)
    answers = [rendered[s:e] for s, e, r in spans if r == "answer"]
    assert answers == [doc.answer()]
    roles = token_roles(spans, char_offsets(rendered))
    answer_chars = "".join(ch for ch, r in zip(rendered, roles) if r == "answer")
    assert answer_chars == doc.answer()


def test_tool_messages_native_and_text():
    doc = chat_doc("tool.plain")
    native = to_messages(doc)
    assert native[1]["tool_calls"][0]["function"]["name"] == "calculator"
    assert native[2]["role"] == "tool"
    text = to_messages(doc, tool_calls="text")
    assert "calculator" in text[1]["content"]
    spans = rendered_spans(doc, fake_template(text))
    assert {r for _, _, r in spans} >= {"call", "context", "answer"}


def test_plain_text_spans():
    doc = build(make_id(Cell("arithmetic", "max", 2, "words", "exercise.plain"), 3))
    text = to_text(doc)
    spans = text_spans(doc)
    assert [text[s:e] for s, e, r in spans if r == "answer"] == [doc.answer()]
    rendered = "<bos>" + text + "<eos>"
    assert [rendered[s:e] for s, e, r in rendered_spans(doc, rendered) if r == "answer"] == [doc.answer()]


def test_special_tokens_are_framing():
    assert token_roles([(0, 5, "answer")], [(0, 0), (0, 2), (2, 5), (5, 6)]) == [
        "framing", "answer", "answer", "framing"]


def test_report():
    roles = ["framing", "slot", "answer", "answer"]
    r = make_report("x", roles, [1.0, 2.0, 0.5, 1.5], [True, False, True, True], end_hit=True)
    assert r["correct"] is True
    assert r["loss"]["answer"] == 1.0 and r["tokens"]["answer"] == 2
    assert make_report("x", roles, [0] * 4, [True, True, True, False])["correct"] is False
    assert make_report("x", roles, [0] * 4, [True] * 4, end_hit=False)["correct"] is False
    assert "correct" not in make_report("x", ["framing"], [0.0], [True])


def test_a_wrong_tool_call_is_a_wrong_answer():
    roles = ["framing", "call", "call", "context", "answer"]
    r = make_report("x", roles, [0.0] * 5, [True, False, True, True, True], end_hit=True)
    assert r["exact"] == {"answer": True, "call": False} and r["correct"] is False
    r = make_report("x", roles, [0.0] * 5, [False, True, True, False, True], end_hit=True)
    assert r["exact"] == {"answer": True, "call": True} and r["correct"] is True


def test_tool_call_found_in_a_template_with_its_own_layout():
    doc = build(make_id(Cell("arithmetic", "add", 4, "words", "tool.plain"), 2))
    call = doc.messages[1].tool_call
    expr = call["arguments"]["expression"]
    # A template that writes the call its own way: other key order, own markers.
    parts = []
    for m in to_messages(doc, tool_calls="text"):
        if m["role"] == "assistant" and m["content"].startswith("{"):
            parts.append('[CALL]{"name": "calculator", "arguments": {"expression": "%s"}}[/CALL]' % expr)
        else:
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
    rendered = "\n".join(parts)
    spans = rendered_spans(doc, rendered)
    assert [rendered[s:e] for s, e, r in spans if r == "call"] == [expr]
    assert [rendered[s:e] for s, e, r in spans if r == "answer"] == [doc.answer()]
    assert [rendered[s:e] for s, e, r in spans if r == "context"] == [doc.parts[2].content]
