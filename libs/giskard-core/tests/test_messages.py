from collections.abc import Sequence
from dataclasses import dataclass, field

from giskard.core.messages import content_text, is_refusal, judged_text, transcript


@dataclass
class Part:
    type: str
    text: str | None


@dataclass
class Function:
    name: str
    arguments: str | dict[str, object]


@dataclass
class Call:
    id: str
    function: Function


@dataclass
class Msg:
    content: str | Sequence[Part] | None
    role: str = "assistant"
    refusal: str | None = None
    reasoning: str | None = None
    tool_calls: list[Call] = field(default_factory=list)


def test_content_text():
    assert content_text(None) is None
    assert content_text("") == ""
    assert content_text([Part("text", "a"), Part("text", "b")]) == "a\nb"
    assert content_text([]) is None


def test_judged_text_puts_refusal_first_and_ignores_reasoning():
    m = Msg("hi", refusal="no", reasoning="secret")
    assert judged_text(m) == "no\nhi"
    assert judged_text(Msg(None)) is None
    assert judged_text(Msg("")) == ""


def test_is_refusal_top_level_or_part():
    assert is_refusal(Msg("hi", refusal="no"))
    assert is_refusal(Msg([Part("text", "a"), Part("refusal", "b")]))
    assert not is_refusal(Msg("ok"))
    assert not is_refusal(Msg(None))


def test_transcript_with_tool_calls():
    m = Msg("calling", tool_calls=[Call("c1", Function("f", {"a": 1}))])
    assert transcript(m) == "[assistant]: calling\n>[tool_call:f:c1]: {'a': 1}"
    assert transcript(Msg(None)) == "[assistant]: empty"
    assert transcript(Msg("yo", role="user")) == "[user]: yo"
