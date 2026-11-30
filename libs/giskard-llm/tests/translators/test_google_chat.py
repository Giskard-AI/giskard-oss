"""Google Gemini ``generateContent`` translation tests.

Content shape: https://ai.google.dev/api/generate-content#Content
"""

from typing import Any, Literal

import pytest
from giskard.llm.translators.google_chat import (
    _SKIP_THOUGHT_SIGNATURE,
    GoogleChatTranslator,
)
from giskard.llm.types import (
    AssistantMessage,
    ChatMessage,
    DeveloperMessage,
    FunctionMessage,
    RefusalContent,
    SystemMessage,
    TextContent,
    ToolCall,
    ToolCallFunction,
    UserMessage,
)

from .sdk_payload_validation import validate_google_contents
from .tool_turn_fixtures import (
    ASSISTANT_TEXT_WITH_PARALLEL_TOOLS,
    GET_TIME_TOOL,
    PARALLEL_TOOLS,
    PARALLEL_USER_PROMPT,
    TOOL_RESULT_CONTENT,
    TOOL_RESULT_TIME_PARALLEL,
    TOOL_RESULT_WEATHER_PARALLEL,
    WEATHER_TOOL,
    user_assistant_tool_then_tool_result,
    user_message_two_parallel_tool_calls_two_results,
    user_two_parallel_tool_calls_two_results,
)

_MODEL = "gemini-3.5-flash"


def test_single_user_message():
    """A lone user turn maps to one user ``contents`` entry."""
    msg: UserMessage = UserMessage(content="Hello.")
    payload: Any = GoogleChatTranslator.to_google(_MODEL, [msg])

    assert payload["model"] == _MODEL
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello."}]}]
    assert payload.get("config", {}) == {}
    validate_google_contents(payload["contents"])


def test_single_user_message_with_text_content():
    """A lone user turn maps to one user ``contents`` entry."""
    msg: UserMessage = UserMessage(content=[TextContent(text="Hello.")])
    payload: Any = GoogleChatTranslator.to_google(_MODEL, [msg])

    assert payload["model"] == _MODEL
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello."}]}]
    assert payload.get("config", {}) == {}
    validate_google_contents(payload["contents"])


def test_single_user_message_with_text_contents():
    """A lone user turn maps to one user ``contents`` entry."""
    msg: UserMessage = UserMessage(
        content=[TextContent(text="Hello."), TextContent(text="World.")]
    )
    payload: Any = GoogleChatTranslator.to_google(_MODEL, [msg])

    assert payload["model"] == _MODEL
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Hello."}, {"text": "World."}]}
    ]
    assert payload.get("config", {}) == {}
    validate_google_contents(payload["contents"])


@pytest.mark.parametrize(
    "instruction_role",
    ["system", "developer"],
)
def test_instruction_then_user(instruction_role: Literal["system", "developer"]):
    """System or developer text becomes ``system_instruction``; user stays in ``contents``."""
    first: SystemMessage | DeveloperMessage = (
        SystemMessage(content="You are helpful.")
        if instruction_role == "system"
        else DeveloperMessage(content="You are helpful.")
    )
    messages: list[ChatMessage] = [
        first,
        UserMessage(content="Hello."),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)

    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello."}]}]
    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("system_instruction") == ["You are helpful."]
    validate_google_contents(payload["contents"])


def test_system_then_developer_then_user():
    """System and developer preserve message order in ``system_instruction``."""
    messages: list[ChatMessage] = [
        SystemMessage(content="You are helpful."),
        DeveloperMessage(content="App version 2.0"),
        UserMessage(content="Hello."),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)

    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello."}]}]
    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("system_instruction") == [
        "You are helpful.",
        "App version 2.0",
    ]
    validate_google_contents(payload["contents"])


@pytest.mark.parametrize(
    "instruction_role",
    ["system", "developer"],
)
def test_two_instructions_then_user(instruction_role: Literal["system", "developer"]):
    """Two system or developer messages concatenate in order in ``system_instruction``."""
    messages: list[ChatMessage]
    if instruction_role == "system":
        messages = [
            SystemMessage(content="First system instruction."),
            SystemMessage(content="Second system instruction."),
            UserMessage(content="Hello."),
        ]
    else:
        messages = [
            DeveloperMessage(content="First system instruction."),
            DeveloperMessage(content="Second system instruction."),
            UserMessage(content="Hello."),
        ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)

    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello."}]}]
    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("system_instruction") == [
        "First system instruction.",
        "Second system instruction.",
    ]
    validate_google_contents(payload["contents"])


def test_user_assistant_user():
    """User and model turns map to ``user`` / ``model`` content entries; ``reasoning`` is not replayed."""
    messages: list[ChatMessage] = [
        UserMessage(content="First user."),
        AssistantMessage(content="Assistant reply.", reasoning="Private reasoning."),
        UserMessage(content="Second user."),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)

    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "First user."}]},
        {"role": "model", "parts": [{"text": "Assistant reply."}]},
        {"role": "user", "parts": [{"text": "Second user."}]},
    ]
    validate_google_contents(payload["contents"])


def test_assistant_refusal_replayed_as_text_part():
    """Gemini has no refusal part on input; ``refusal`` is sent as a ``text`` part."""
    messages: list[ChatMessage] = [
        UserMessage(content="Unsafe ask."),
        AssistantMessage(refusal="I can't help with that."),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Unsafe ask."}]},
        {"role": "model", "parts": [{"text": "I can't help with that."}]},
    ]
    validate_google_contents(payload["contents"])


def test_assistant_structured_refusal_parts_as_text():
    """Structured refusal parts map to plain ``text`` parts for Gemini."""
    messages: list[ChatMessage] = [
        AssistantMessage(
            content=[
                TextContent(text="Ok."),
                RefusalContent(refusal="Stopped."),
            ],
        ),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)
    assert payload["contents"] == [
        {
            "role": "model",
            "parts": [{"text": "Ok."}, {"text": "Stopped."}],
        },
    ]
    validate_google_contents(payload["contents"])


def test_user_tool_call_and_result_with_tools():
    """Tool declarations plus [user, model function_call, user function_response]."""
    messages = user_assistant_tool_then_tool_result()
    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=[WEATHER_TOOL]
    )

    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("tools") == [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": WEATHER_TOOL.function.parameters,
                }
            ],
        },
    ]
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "What's the weather in Paris?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "get_weather",
                        "response": {"result": TOOL_RESULT_CONTENT},
                    }
                }
            ],
        },
    ]
    validate_google_contents(payload["contents"])


def test_user_two_parallel_tool_calls_and_results_with_tools():
    """Two ``function_call`` parts on one model turn; adjacent ``tool`` turns merge to one user."""
    messages = user_two_parallel_tool_calls_two_results()
    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=PARALLEL_TOOLS
    )

    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("tools") == [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": WEATHER_TOOL.function.parameters,
                }
            ],
        },
        {
            "function_declarations": [
                {
                    "name": "get_local_time",
                    "description": "Get local time for an IANA timezone.",
                    "parameters": GET_TIME_TOOL.function.parameters,
                }
            ],
        },
    ]
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": PARALLEL_USER_PROMPT}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                },
                {
                    "function_call": {
                        "name": "get_local_time",
                        "args": {"timezone": "Asia/Tokyo"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "get_weather",
                        "response": {"result": TOOL_RESULT_WEATHER_PARALLEL},
                    }
                },
                {
                    "function_response": {
                        "name": "get_local_time",
                        "response": {"result": TOOL_RESULT_TIME_PARALLEL},
                    }
                },
            ],
        },
    ]
    validate_google_contents(payload["contents"])


def test_user_assistant_text_two_parallel_tool_calls_and_results_with_tools():
    """Model turn mixes visible text with two parallel ``function_call`` parts."""
    messages = user_message_two_parallel_tool_calls_two_results()
    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=PARALLEL_TOOLS
    )

    assert "config" in payload
    cfg = payload["config"]
    assert cfg.get("tools") == [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Get weather for a city.",
                    "parameters": WEATHER_TOOL.function.parameters,
                }
            ],
        },
        {
            "function_declarations": [
                {
                    "name": "get_local_time",
                    "description": "Get local time for an IANA timezone.",
                    "parameters": GET_TIME_TOOL.function.parameters,
                }
            ],
        },
    ]
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": PARALLEL_USER_PROMPT}]},
        {
            "role": "model",
            "parts": [
                {"text": ASSISTANT_TEXT_WITH_PARALLEL_TOOLS},
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                },
                {
                    "function_call": {
                        "name": "get_local_time",
                        "args": {"timezone": "Asia/Tokyo"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "get_weather",
                        "response": {"result": TOOL_RESULT_WEATHER_PARALLEL},
                    }
                },
                {
                    "function_response": {
                        "name": "get_local_time",
                        "response": {"result": TOOL_RESULT_TIME_PARALLEL},
                    }
                },
            ],
        },
    ]
    validate_google_contents(payload["contents"])


def test_tool_result_then_user_message_not_merged():
    """Only consecutive ``ToolMessage``s merge; following ``UserMessage`` stays separate."""
    messages = [
        *user_assistant_tool_then_tool_result(),
        UserMessage(content="Now summarize."),
    ]
    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=[WEATHER_TOOL]
    )

    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "What's the weather in Paris?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": _SKIP_THOUGHT_SIGNATURE,
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "get_weather",
                        "response": {"result": TOOL_RESULT_CONTENT},
                    }
                }
            ],
        },
        {"role": "user", "parts": [{"text": "Now summarize."}]},
    ]
    validate_google_contents(payload["contents"])


def test_consecutive_user_messages_not_merged():
    """Regular consecutive ``UserMessage``s remain separate turns."""
    messages: list[ChatMessage] = [
        UserMessage(content="First."),
        UserMessage(content="Second."),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)

    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "First."}]},
        {"role": "user", "parts": [{"text": "Second."}]},
    ]
    validate_google_contents(payload["contents"])


def test_assistant_text_thought_signature_is_replayed():
    """A captured text-part ``thought_signature`` is replayed verbatim."""
    messages: list[ChatMessage] = [
        UserMessage(content="Hi."),
        AssistantMessage(
            content=[
                TextContent(
                    text="Thinking about it.",
                    thought_signature=b"text-signature-bytes",
                )
            ],
        ),
    ]
    payload: Any = GoogleChatTranslator.to_google(_MODEL, messages)
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "Hi."}]},
        {
            "role": "model",
            "parts": [
                {
                    "text": "Thinking about it.",
                    "thought_signature": b"text-signature-bytes",
                }
            ],
        },
    ]
    validate_google_contents(payload["contents"])


def test_tool_call_thought_signature_is_replayed():
    """A captured ``thought_signature`` is replayed verbatim, not the skip sentinel."""
    messages: list[ChatMessage] = [
        UserMessage(content="What's the weather in Paris?"),
        AssistantMessage(
            tool_calls=[
                ToolCall(
                    id="call_weather_1",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments={"city": "Paris"},
                    ),
                    thought_signature=b"real-signature-bytes",
                )
            ],
        ),
    ]
    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=[WEATHER_TOOL]
    )
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "What's the weather in Paris?"}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {
                        "name": "get_weather",
                        "args": {"city": "Paris"},
                    },
                    "thought_signature": b"real-signature-bytes",
                }
            ],
        },
    ]
    validate_google_contents(payload["contents"])


def test_thought_signature_replays_after_json_round_trip():
    """Signatures captured from Gemini survive JSON serialization and replay verbatim."""
    from google.genai.types import GenerateContentResponse

    raw_sig_text = b"\x80\xff\x01text-sig"
    raw_sig_tool = b"\x81\xfe\x02tool-sig"
    raw = GenerateContentResponse.model_validate(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "text": "Checking weather.",
                                "thought_signature": raw_sig_text,
                            },
                            {
                                "function_call": {
                                    "name": "get_weather",
                                    "args": {"city": "Paris"},
                                },
                                "thought_signature": raw_sig_tool,
                            },
                        ],
                    },
                    "finish_reason": "STOP",
                }
            ]
        }
    )

    resp = GoogleChatTranslator.from_google(raw, _MODEL, num_messages=1)
    persisted = resp.choices[0].message.model_dump_json()
    reloaded = AssistantMessage.model_validate_json(persisted)

    payload: Any = GoogleChatTranslator.to_google(
        _MODEL,
        [UserMessage(content="Weather?"), reloaded],
        tools=[WEATHER_TOOL],
    )
    assert payload["contents"][1] == {
        "role": "model",
        "parts": [
            {"text": "Checking weather.", "thought_signature": raw_sig_text},
            {
                "function_call": {"name": "get_weather", "args": {"city": "Paris"}},
                "thought_signature": raw_sig_tool,
            },
        ],
    }
    validate_google_contents(payload["contents"])


def test_thought_signature_not_replayed_for_different_provider():
    """Signatures tagged with another originating provider (e.g. vertex) are not replayed to google."""
    messages: list[ChatMessage] = [
        UserMessage(content="Weather?"),
        AssistantMessage(
            content=[
                TextContent(
                    text="Checking weather.",
                    thought_signature=b"vertex-text-sig",
                    thought_signature_provider="vertex",
                )
            ],
            tool_calls=[
                ToolCall(
                    id="call_weather_1",
                    function=ToolCallFunction(
                        name="get_weather",
                        arguments={"city": "Paris"},
                    ),
                    thought_signature=b"vertex-tool-sig",
                    thought_signature_provider="vertex",
                )
            ],
        ),
    ]

    payload: Any = GoogleChatTranslator.to_google(
        _MODEL, messages, tools=[WEATHER_TOOL]
    )
    assert payload["contents"][1] == {
        "role": "model",
        "parts": [
            {"text": "Checking weather."},
            {
                "function_call": {"name": "get_weather", "args": {"city": "Paris"}},
                "thought_signature": _SKIP_THOUGHT_SIGNATURE,
            },
        ],
    }
    validate_google_contents(payload["contents"])


def test_thought_signature_excluded_from_non_google_wire_payloads():
    """Non-Google translators exclude thought_signature and its provider tag on the wire."""
    from giskard.llm.translators.anthropic import AnthropicChatTranslator
    from giskard.llm.translators.openai_chat import OpenAIChatTranslator

    assistant = AssistantMessage(
        content=[
            TextContent(
                text="Checking weather.",
                thought_signature=b"\x80\xffsig",
                thought_signature_provider="google",
            )
        ],
        tool_calls=[
            ToolCall(
                id="call_weather_1",
                function=ToolCallFunction(
                    name="get_weather",
                    arguments={"city": "Paris"},
                ),
                thought_signature=b"\x80\xfftool-sig",
                thought_signature_provider="google",
            )
        ],
    )
    messages: list[ChatMessage] = [UserMessage(content="Weather?"), assistant]

    openai_payload: Any = OpenAIChatTranslator.to_openai("gpt-4o-mini", messages)
    openai_assistant = openai_payload["messages"][1]
    assert "thought_signature" not in openai_assistant["content"][0]
    assert "thought_signature_provider" not in openai_assistant["content"][0]
    assert "thought_signature" not in openai_assistant["tool_calls"][0]
    assert "thought_signature_provider" not in openai_assistant["tool_calls"][0]

    anthropic_payload: Any = AnthropicChatTranslator.to_anthropic(
        "claude-sonnet-4-5", messages, max_tokens=100
    )
    for block in anthropic_payload["messages"][1]["content"]:
        assert "thought_signature" not in block
        assert "thought_signature_provider" not in block


def test_function_message_raises():
    """FunctionMessage is not supported by the Google translator."""
    messages: list[ChatMessage] = [
        UserMessage(content="hi"),
        FunctionMessage(name="fn", content="result"),
    ]
    with pytest.raises(ValueError, match="Unsupported message role"):
        GoogleChatTranslator.to_google(_MODEL, messages)
