from giskard.core import messages as m
from openai.types.chat import ChatCompletion, ChatCompletionMessage


def test_judged_text_content_and_refusal_never_reasoning():
    msg = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": "answer",
            "refusal": "no",
            "reasoning": "secret",
        }
    )
    assert m.judged_text(msg) == "no\nanswer"


def test_judged_text_parts_and_dicts():
    assert (
        m.judged_text(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "refusal", "refusal": "b"},
                ],
                "reasoning": "secret",
            }
        )
        == "a\nb"
    )
    assert m.judged_text({"role": "user", "content": "hi"}) == "hi"
    assert m.judged_text({"role": "assistant", "content": None}) is None


def test_is_refusal():
    assert m.is_refusal({"role": "assistant", "refusal": "no"})
    assert m.is_refusal(
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
    )
    assert not m.is_refusal({"role": "assistant", "content": "ok"})
    assert not m.is_refusal(
        {"role": "assistant", "content": [{"type": "text", "text": "x"}]}
    )


def test_transcript_format_matches_giskard_llm():
    msgs = [
        m.user_message("hi"),
        m.assistant_message(
            "calling", tool_calls=[m.tool_call("f", {"a": 1}, id="c1")]
        ),
        m.tool_message("done", "c1"),
        m.assistant_message(None),
    ]
    assert m.transcript(msgs) == (
        "[user]: hi\n"
        "[assistant]: calling\n>[tool_call:f:c1]: {'a': 1}\n"
        "[tool]: done\n"
        "[assistant]: empty"
    )


def test_transcript_unparseable_arguments_kept_raw():
    msg = m.assistant_message(None, tool_calls=[m.tool_call("f", "not json", id="c")])
    assert m.transcript([msg]) == "[assistant]: empty\n>[tool_call:f:c]: not json"


def test_constructors_generate_ids_and_are_sdk_valid():
    tc = m.tool_call("f", {"x": 1})
    assert tc.id and tc.function.arguments == '{"x": 1}'
    assert m.tool_call("f", {"x": 1}).id != tc.id
    assert m.user_message("hi") == {"role": "user", "content": "hi"}
    assert m.tool_message("r", "c") == {
        "role": "tool",
        "content": "r",
        "tool_call_id": "c",
    }
    a = m.assistant_message("x", tool_calls=[tc])
    assert ChatCompletionMessage.model_validate(a.model_dump()) == a


def test_chat_completion_builder():
    cc = m.chat_completion("hello", model="hub")
    assert isinstance(cc, ChatCompletion)
    assert ChatCompletion.model_validate(cc.model_dump()) == cc
    assert cc.id and cc.created > 0 and cc.object == "chat.completion"
    assert cc.choices[0].message.content == "hello"
    assert cc.choices[0].finish_reason == "stop"
    tools = m.chat_completion(
        m.assistant_message(None, tool_calls=[m.tool_call("f", {})])
    )
    assert tools.choices[0].finish_reason == "tool_calls"


def test_public_surface():
    import giskard.core as core

    assert core.messages is m
