"""Google Gemini Interactions (response API) translation tests.

Request shape mirrors :meth:`giskard.llm.translators.google_response.GoogleResponseTranslator.to_google`.
Each :class:`~giskard.llm.types.ResponseEasyInputMessage` and message item serializes to one
``StepParam`` (``content`` + ``type``); :class:`~giskard.llm.types.ResponseFunctionToolCall`
matches assistant replay as a ``function_call`` step (``id``, not ``call_id``);
:class:`~giskard.llm.types.ResponseFunctionCallOutput` becomes a ``function_result`` step.
``None`` from system/developer turns is dropped.

**Step mapping** (Gemini Interactions ``StepParam.type``): ``user`` becomes
``user_input``; ``assistant`` becomes ``model_output`` (same for
:class:`~giskard.llm.types.ResponseOutputMessage`).
:class:`~giskard.llm.types.ResponseOutputFunctionCall` is ``function_call``.
System and developer text is not emitted as turns: it is merged into ``system_instruction``.

For **return** mapping -> :class:`~giskard.llm.types.ResponseResult`, see ``test_google_response_return.py``.
For **generateContent** -> :class:`~giskard.llm.types.CompletionResponse`, see ``test_google_chat_return.py``.
"""

from typing import Literal

import pytest
from giskard.llm.translators.google_response import (
    GoogleResponseTranslator,
    _with_skip_thought_signatures,
)
from giskard.llm.types import (
    ResponseEasyInputMessage,
    ResponseFunctionCallOutput,
    ResponseFunctionToolCall,
    ResponseInputItem,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
)

from .sdk_payload_validation import validate_google_interaction_params
from .tool_turn_fixtures import (
    ASSISTANT_TEXT_WITH_PARALLEL_TOOLS,
    GET_TIME_TOOL,
    PARALLEL_TOOLS,
    PARALLEL_USER_PROMPT,
    TOOL_CALL_ID,
    TOOL_CALL_ID_TIME_PARALLEL,
    TOOL_CALL_ID_WEATHER_PARALLEL,
    TOOL_RESULT_CONTENT,
    TOOL_RESULT_TIME_PARALLEL,
    TOOL_RESULT_WEATHER_PARALLEL,
    WEATHER_TOOL,
    google_response_user_assistant_text_two_parallel_tool_calls_and_results,
    google_response_user_tool_call_then_result,
    google_response_user_two_parallel_tool_calls_and_results,
)

_MODEL = "gemini-3.5-flash"


def _message(
    role: Literal["user", "assistant", "system", "developer"],
    content: str,
) -> ResponseInputItem:
    """Easy message items with an explicit ``type`` (so system text is not mixed with user)."""
    return ResponseEasyInputMessage(
        role=role,
        content=content,
    )


def test_string_input():
    """Plain string input is passed through as ``input`` (typical one-shot prompt)."""
    user_prompt = "Hello."
    payload = GoogleResponseTranslator.to_google(_MODEL, user_prompt)

    assert payload["model"] == _MODEL
    assert payload["input"] == user_prompt
    assert "system_instruction" not in payload
    validate_google_interaction_params(payload)


def test_string_input_with_instructions():
    """``instructions`` becomes ``system_instruction``; user text stays in ``input``."""
    user_prompt = "Hello."
    payload = GoogleResponseTranslator.to_google(
        _MODEL,
        user_prompt,
        instructions="You are helpful.",
    )

    assert payload["model"] == _MODEL
    assert payload["input"] == user_prompt
    assert payload.get("system_instruction") == "You are helpful."
    validate_google_interaction_params(payload)


_TEXT = {"type": "text"}


def _text_part(text: str) -> dict[str, str]:
    return {**_TEXT, "text": text}


def _msg_step(
    step_type: Literal["user_input", "model_output"], text: str
) -> dict[str, object]:
    """One ``ResponseEasyInputMessage`` serializes to a single Interactions step dict."""
    return {"content": [_text_part(text)], "type": step_type}


def _model_function_call_turn(
    call_id: str, name: str, arguments: dict[str, object]
) -> dict[str, object]:
    """Input ``ResponseFunctionToolCall`` matches assistant replay shape (Interactions API)."""
    return {
        "type": "function_call",
        "id": call_id,
        "name": name,
        "arguments": arguments,
    }


# Gemini 3 rejects a replayed ``function_call`` that has no thought signature
# (400 "Request contains an invalid argument"). The Interactions ``function_call``
# step has no signature field; the signature lives on the preceding ``thought``
# step, so the translator emits this sentinel thought when none is replayed.
_SKIP_THOUGHT = {
    "type": "thought",
    "signature": "skip_thought_signature_validator",
}


def _user_function_result_turn(
    call_id: str, name: str, result: str
) -> dict[str, object]:
    """``ResponseFunctionCallOutput`` -> ``function_result`` step (Gemini API)."""
    return {
        "type": "function_result",
        "call_id": call_id,
        "name": name,
        "result": result,
    }


@pytest.mark.parametrize(
    "instruction_role",
    ["system", "developer"],
)
def test_message_instruction_then_user(
    instruction_role: Literal["system", "developer"],
):
    """System or developer is folded to ``system_instruction``; only user in ``input`` (like chat)."""
    items: list[ResponseInputItem] = [
        _message(instruction_role, "You are helpful."),
        _message("user", "Hello."),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)

    assert payload["input"] == [_msg_step("user_input", "Hello.")]
    assert payload.get("system_instruction") == "You are helpful."
    validate_google_interaction_params(payload)


def test_message_system_then_developer_then_user():
    """System and developer concatenate in order in ``system_instruction``; user in ``input``."""
    items: list[ResponseInputItem] = [
        _message("system", "You are helpful."),
        _message("developer", "App version 2.0"),
        _message("user", "Hello."),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)

    assert payload["input"] == [_msg_step("user_input", "Hello.")]
    assert payload.get("system_instruction") == "You are helpful.\nApp version 2.0"
    validate_google_interaction_params(payload)


@pytest.mark.parametrize(
    "instruction_role",
    ["system", "developer"],
)
def test_message_two_instructions_then_user(
    instruction_role: Literal["system", "developer"],
):
    """Two system or developer lines join ``system_instruction``; one user text in ``input``."""
    items: list[ResponseInputItem]
    if instruction_role == "system":
        items = [
            _message("system", "First system instruction."),
            _message("system", "Second system instruction."),
            _message("user", "Hello."),
        ]
    else:
        items = [
            _message("developer", "First system instruction."),
            _message("developer", "Second system instruction."),
            _message("user", "Hello."),
        ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)

    assert payload["input"] == [_msg_step("user_input", "Hello.")]
    assert (
        payload.get("system_instruction")
        == "First system instruction.\nSecond system instruction."
    )
    validate_google_interaction_params(payload)


def test_message_user_assistant_user():
    """User and assistant turns map to a flat list of turn dicts in ``input``."""
    items: list[ResponseInputItem] = [
        _message("user", "First user."),
        _message("assistant", "Assistant reply."),
        _message("user", "Second user."),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)

    assert payload["input"] == [
        _msg_step("user_input", "First user."),
        _msg_step("model_output", "Assistant reply."),
        _msg_step("user_input", "Second user."),
    ]
    assert "system_instruction" not in payload
    validate_google_interaction_params(payload)


def test_user_tool_call_and_result_with_tools():
    """Tool declaration plus user text, model turn ``function_call``, then user ``function_result``."""
    items = google_response_user_tool_call_then_result()
    payload = GoogleResponseTranslator.to_google(_MODEL, items, tools=[WEATHER_TOOL])

    assert payload.get("tools") == [
        {"type": "function", **WEATHER_TOOL.function.model_dump()},
    ]
    assert payload.get("input") == [
        _msg_step("user_input", "What's the weather in Paris?"),
        _SKIP_THOUGHT,
        _model_function_call_turn(TOOL_CALL_ID, "get_weather", {"city": "Paris"}),
        _user_function_result_turn(TOOL_CALL_ID, "get_weather", TOOL_RESULT_CONTENT),
    ]
    validate_google_interaction_params(payload)


def test_user_two_parallel_tool_calls_and_results_with_tools():
    """Two model-turn ``function_call`` entries, then two user turns with ``function_result`` each."""
    items = google_response_user_two_parallel_tool_calls_and_results()
    payload = GoogleResponseTranslator.to_google(_MODEL, items, tools=PARALLEL_TOOLS)

    assert payload.get("tools") == [
        {"type": "function", **WEATHER_TOOL.function.model_dump()},
        {"type": "function", **GET_TIME_TOOL.function.model_dump()},
    ]
    assert payload.get("input") == [
        _msg_step("user_input", PARALLEL_USER_PROMPT),
        _SKIP_THOUGHT,
        _model_function_call_turn(
            TOOL_CALL_ID_WEATHER_PARALLEL,
            "get_weather",
            {"city": "Paris"},
        ),
        _model_function_call_turn(
            TOOL_CALL_ID_TIME_PARALLEL,
            "get_local_time",
            {"timezone": "Asia/Tokyo"},
        ),
        _user_function_result_turn(
            TOOL_CALL_ID_WEATHER_PARALLEL,
            "get_weather",
            TOOL_RESULT_WEATHER_PARALLEL,
        ),
        _user_function_result_turn(
            TOOL_CALL_ID_TIME_PARALLEL,
            "get_local_time",
            TOOL_RESULT_TIME_PARALLEL,
        ),
    ]
    validate_google_interaction_params(payload)


def test_user_assistant_text_two_parallel_tool_calls_and_results_with_tools():
    """Assistant text turn, two model-turn ``function_call`` entries, then two ``function_result`` user turns."""
    items = google_response_user_assistant_text_two_parallel_tool_calls_and_results()
    payload = GoogleResponseTranslator.to_google(_MODEL, items, tools=PARALLEL_TOOLS)

    assert payload.get("tools") == [
        {"type": "function", **WEATHER_TOOL.function.model_dump()},
        {"type": "function", **GET_TIME_TOOL.function.model_dump()},
    ]
    assert payload.get("input") == [
        _msg_step("user_input", PARALLEL_USER_PROMPT),
        _msg_step("model_output", ASSISTANT_TEXT_WITH_PARALLEL_TOOLS),
        _SKIP_THOUGHT,
        _model_function_call_turn(
            TOOL_CALL_ID_WEATHER_PARALLEL,
            "get_weather",
            {"city": "Paris"},
        ),
        _model_function_call_turn(
            TOOL_CALL_ID_TIME_PARALLEL,
            "get_local_time",
            {"timezone": "Asia/Tokyo"},
        ),
        _user_function_result_turn(
            TOOL_CALL_ID_WEATHER_PARALLEL,
            "get_weather",
            TOOL_RESULT_WEATHER_PARALLEL,
        ),
        _user_function_result_turn(
            TOOL_CALL_ID_TIME_PARALLEL,
            "get_local_time",
            TOOL_RESULT_TIME_PARALLEL,
        ),
    ]
    validate_google_interaction_params(payload)


def test_assistant_message_mixed_output_text_and_refusal_maps_to_text_parts():
    """Structured assistant content with text + refusal maps to plain Gemini ``text`` parts."""
    items: list[ResponseInputItem] = [
        ResponseOutputMessage(
            role="assistant",
            content=[
                ResponseOutputText(text="Partial."),
                ResponseOutputRefusal(refusal="Stopped."),
            ],
        ),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)
    assert payload["input"] == [
        {
            "content": [
                {"type": "text", "text": "Partial."},
                {"type": "text", "text": "Stopped."},
            ],
            "type": "model_output",
        }
    ]
    validate_google_interaction_params(payload)


def test_response_format_pydantic_class_becomes_text_response_format():
    """A Pydantic ``response_format`` is converted to the SDK's ``TextResponseFormatParam``
    dict (``type``/``mime_type``/``schema``), mirroring the openai/anthropic translators,
    instead of being passed through as a raw, unserializable class."""
    from pydantic import BaseModel

    class Answer(BaseModel):
        value: int

    payload = GoogleResponseTranslator.to_google(
        _MODEL, "Hello.", response_format=Answer
    )

    assert payload.get("response_mime_type") == "application/json"
    assert payload.get("response_format") == {
        "type": "text",
        "mime_type": "application/json",
        "schema": Answer.model_json_schema(),
    }
    validate_google_interaction_params(payload)


def test_reasoning_item_serializes_to_thought_step():
    """A reasoning item replays as a ``thought`` step (summary + signature)."""
    from giskard.llm.types import ResponseReasoningItem, ResponseReasoningSummary

    payload = GoogleResponseTranslator.to_google(
        _MODEL,
        [
            _message("user", "Hi"),
            ResponseReasoningItem(
                id="thought_int_0",
                summary=[ResponseReasoningSummary(text="Greeting")],
                encrypted_content="sig-abc",
            ),
            ResponseOutputMessage(content=[ResponseOutputText(text="Hello")]),
            _message("user", "Bye"),
        ],
    )
    assert list(payload["input"])[1] == {
        "type": "thought",
        "summary": [{"type": "text", "text": "Greeting"}],
        "signature": "sig-abc",
    }
    validate_google_interaction_params(payload)


def test_reasoning_item_without_summary_falls_back_to_content():
    """Raw reasoning text is replayed as the summary rather than dropped."""
    from giskard.llm.types import ResponseReasoningItem, ResponseReasoningText

    payload = GoogleResponseTranslator.to_google(
        _MODEL,
        [
            _message("user", "Hi"),
            ResponseReasoningItem(
                id="rs_1", content=[ResponseReasoningText(text="Raw thinking")]
            ),
        ],
    )
    assert list(payload["input"])[1] == {
        "type": "thought",
        "summary": [{"type": "text", "text": "Raw thinking"}],
    }


def test_sequential_tool_rounds_each_get_a_skip_thought():
    """Gemini 3 needs a signature on every sequential round, not just the first."""
    items: list[ResponseInputItem] = [
        ResponseEasyInputMessage(role="user", content="Weather then time?"),
        ResponseFunctionToolCall(
            name="get_weather", call_id="call_1", arguments={"city": "Paris"}
        ),
        ResponseFunctionCallOutput(name="get_weather", call_id="call_1", output="ok"),
        ResponseFunctionToolCall(
            name="get_local_time", call_id="call_2", arguments={"timezone": "UTC"}
        ),
        ResponseFunctionCallOutput(
            name="get_local_time", call_id="call_2", output="noon"
        ),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items, tools=PARALLEL_TOOLS)

    assert payload["input"] == [
        _msg_step("user_input", "Weather then time?"),
        _SKIP_THOUGHT,
        _model_function_call_turn("call_1", "get_weather", {"city": "Paris"}),
        _user_function_result_turn("call_1", "get_weather", "ok"),
        _SKIP_THOUGHT,
        _model_function_call_turn("call_2", "get_local_time", {"timezone": "UTC"}),
        _user_function_result_turn("call_2", "get_local_time", "noon"),
    ]
    validate_google_interaction_params(payload)


def test_replayed_thought_signature_is_not_overridden():
    """A real (replayed) thought step must stay as-is: no sentinel is added after it."""
    call = _model_function_call_turn("call_1", "get_weather", {"city": "Paris"})
    real_thought = {"type": "thought", "signature": "real-signature"}

    assert _with_skip_thought_signatures([real_thought, call]) == [real_thought, call]
    # Parallel calls: only the first call of a run is preceded by a thought.
    assert _with_skip_thought_signatures([real_thought, call, call]) == [
        real_thought,
        call,
        call,
    ]


def test_steps_without_function_call_are_unchanged():
    items: list[ResponseInputItem] = [
        ResponseEasyInputMessage(role="user", content="Hi"),
        ResponseOutputMessage(role="assistant", content="Hello"),
    ]
    payload = GoogleResponseTranslator.to_google(_MODEL, items)

    assert payload["input"] == [
        _msg_step("user_input", "Hi"),
        _msg_step("model_output", "Hello"),
    ]


def test_stateful_function_result_only_input_is_unchanged():
    """With ``previous_id`` the server already holds the signed call: nothing to add."""
    items: list[ResponseInputItem] = [
        ResponseFunctionCallOutput(name="get_weather", call_id="call_1", output="ok"),
    ]
    payload = GoogleResponseTranslator.to_google(
        _MODEL, items, previous_id="interaction-1", tools=[WEATHER_TOOL]
    )

    assert payload["input"] == [
        _user_function_result_turn("call_1", "get_weather", "ok")
    ]
