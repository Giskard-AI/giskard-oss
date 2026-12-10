from giskard.core.messages import content_text, is_refusal, judged_text, transcript
from giskard.llm.types import (
    AssistantMessage,
    DeveloperMessage,
    RefusalContent,
    SystemMessage,
    TextContent,
    ToolCall,
    ToolCallFunction,
    UserMessage,
)


def test_reasoning_excluded():
    m = AssistantMessage(content="answer", reasoning="secret thoughts")
    assert judged_text(m) == "answer"


def test_refusal_included():
    m = AssistantMessage(content="hi", refusal="no")
    assert judged_text(m) == "no\nhi"
    assert is_refusal(m)
    part = AssistantMessage(
        content=[TextContent(text="a"), RefusalContent(refusal="b")]
    )
    assert is_refusal(part) and judged_text(part) == "a\nb"
    assert not is_refusal(AssistantMessage(content="ok"))


def test_empty_content():
    assert judged_text(AssistantMessage(content=None)) is None
    assert judged_text(AssistantMessage(content="")) == ""
    assert transcript(AssistantMessage(content=None)) == "[assistant]: empty"


def test_transcript_matches_message_property():
    assert transcript(UserMessage(content="yo")) == UserMessage(content="yo").transcript


def test_transcript_tool_calls():
    m = AssistantMessage(
        content="calling",
        tool_calls=[
            ToolCall(id="c1", function=ToolCallFunction(name="f", arguments={"a": 1}))
        ],
    )
    assert transcript(m) == m.transcript
    assert transcript(m).splitlines()[1].startswith(">[tool_call:f:c1]: ")


def test_content_text_joins_parts_and_keeps_plain_strings():
    assert content_text("hi") == "hi"
    assert content_text(None) is None
    assert content_text([TextContent(text="a"), TextContent(text="b")]) == "a\nb"
    assert content_text([]) is None


def test_non_assistant_messages_share_core_text_and_transcript():
    parts = [TextContent(text="a"), TextContent(text="b")]
    for cls in (SystemMessage, DeveloperMessage, UserMessage):
        m = cls(content=parts)
        assert m.text == content_text(parts) == "a\nb"
        assert m.transcript == transcript(m) == f"[{m.role}]: a\nb"
