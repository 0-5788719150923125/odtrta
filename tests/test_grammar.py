import pytest

from odtrta.grammar import Grammar
from odtrta.rng import Rng


def test_expansion_records_slot_spans():
    g = Grammar({"q": ["<what> {a} plus {b}?"], "what": ["What is", "What's"]})
    e = g.expand("q", Rng("g"), {"a": "12", "b": "30"})
    for start, end, name in e.spans:
        assert e.text[start:end] == {"a": "12", "b": "30"}[name]
    assert e.text.endswith("12 plus 30?")


def test_literal_braces_and_count():
    g = Grammar({"j": ['{{"{k}": 1}}', "x"]})
    assert g.expand("j", Rng("j0"), {"k": "v"}).text in ('{"v": 1}', "x")
    assert g.count("j") == 2


def test_capitalizes_only_an_opening_slot():
    g = Grammar({"s": ["{a} is it"], "t": ["max({a})"]})
    assert g.expand("s", Rng("c"), {"a": "seven"}, capitalize=True).text == "Seven is it"
    assert g.expand("t", Rng("c"), {"a": "seven"}, capitalize=True).text == "max(seven)"


def test_rejects_missing_rules_and_cycles():
    with pytest.raises(ValueError):
        Grammar({"a": ["<missing>"]})
    with pytest.raises(ValueError):
        Grammar({"a": ["<b>"], "b": ["<a>"]})


def test_missing_slot_is_an_error():
    with pytest.raises(KeyError):
        Grammar({"a": ["{x}"]}).expand("a", Rng("m"), {})
