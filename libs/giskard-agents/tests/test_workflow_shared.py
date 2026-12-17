"""One ChatWorkflow loop serves both the legacy and the any-llm path (ENG-2341)."""

import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from giskard.agents.errors import WorkflowError
from giskard.agents.generators import BaseGenerator
from giskard.agents.templates.prompts_manager import PromptsManager
from giskard.agents.tools import tool
from giskard.agents.workflow import ChatWorkflow
from giskard.core.messages import content_text
from pydantic import BaseModel


class Answer(BaseModel):
    value: int


@tool
def double(n: int) -> str:
    """Double a number.

    Parameters
    ----------
    n : int
        Number to double.
    """
    return str(n * 2)


def _legacy(replies: list[tuple[str | None, list[tuple[str, str]]]]):
    from giskard.llm.types import (
        AssistantMessage,
        Choice,
        CompletionResponse,
        ToolCall,
        ToolCallFunction,
    )

    gen = MagicMock(spec=BaseGenerator)
    gen.complete = AsyncMock(
        side_effect=[
            CompletionResponse(
                choices=[
                    Choice(
                        index=0,
                        finish_reason="stop",
                        message=AssistantMessage(
                            content=text,
                            tool_calls=[
                                ToolCall(
                                    id=f"c{i}",
                                    # model_construct: legacy validates arguments on build
                                    function=ToolCallFunction.model_construct(
                                        name=n, arguments=a
                                    ),
                                )
                                for i, (n, a) in enumerate(calls)
                            ]
                            or None,
                        ),
                    )
                ]
            )
            for text, calls in replies
        ]
    )
    return ChatWorkflow(generator=gen)


def _new(
    monkeypatch,
    replies: list[tuple[str | None, list[tuple[str, str]]]],
    **generator_kwargs,
):
    from any_llm import AnyLLM
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionMessage,
        ChatCompletionMessageFunctionToolCall,
        Choice,
        Function,
    )
    from giskard.agents import LLMGenerator

    queue = [
        ChatCompletion(
            id="x",
            created=0,
            model="fake",
            object="chat.completion",
            choices=[
                Choice(
                    index=0,
                    finish_reason="stop",
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=text,
                        tool_calls=[
                            ChatCompletionMessageFunctionToolCall(
                                id=f"c{i}",
                                type="function",
                                function=Function(name=n, arguments=a),
                            )
                            for i, (n, a) in enumerate(calls)
                        ]
                        or None,
                    ),
                )
            ],
        )
        for text, calls in replies
    ]

    class Fake:
        async def acompletion(self, **kwargs):
            return queue.pop(0)

    monkeypatch.setattr(AnyLLM, "create", staticmethod(lambda *a, **k: Fake()))
    return LLMGenerator(model="openai/m", **generator_kwargs).template_workflow()


@pytest.fixture(params=["legacy", pytest.param("new", marks=pytest.mark.any_llm)])
def start(request, monkeypatch):
    def make(replies):
        if request.param == "legacy":
            return _legacy(replies)
        return _new(monkeypatch, replies)

    return make


async def test_templated_workflow_with_tools_and_structured_output(start, tmp_path):
    (tmp_path / "ask.j2").write_text("Double {{ n }}, then answer in JSON.")
    wf = start(
        [
            (None, [("double", json.dumps({"n": 21}))]),
            (json.dumps({"value": 42}), []),
        ]
    )
    workflow = (
        wf.template("ask.j2")
        .with_inputs(n=21)
        .with_tools(double)
        .with_output(Answer)
        .model_copy(
            update={"prompt_manager": PromptsManager(default_prompts_path=tmp_path)}
        )
    )

    chat = await workflow.run()

    assert chat.output == Answer(value=42)
    assert content_text(chat.messages[0].content) == "Double 21, then answer in JSON."
    tool_msg = chat.messages[2]
    assert tool_msg.role == "tool" and content_text(tool_msg.content) == "42"
    assert tool_msg.tool_call_id == "c0"
    assert "[tool]: 42" in chat.transcript


async def test_malformed_tool_arguments_become_tool_error_and_loop_continues(
    start,
):
    wf = start([(None, [("double", "{not json")]), ("sorry", [])])

    chat = await wf.chat("go").with_tools(double).run()

    tool_text = content_text(chat.messages[2].content)
    assert chat.messages[2].role == "tool"
    assert tool_text is not None and "Invalid" in tool_text
    assert content_text(chat.last.content) == "sorry"


async def test_non_object_tool_arguments_become_tool_error(start):
    wf = start([(None, [("double", "[1]")]), ("ok", [])])

    chat = await wf.chat("go").with_tools(double).run()

    assert chat.messages[2].role == "tool"
    assert not chat.failed


@pytest.mark.any_llm
async def test_generator_template_returns_shared_workflow():
    from giskard.agents import LLMGenerator

    wf = LLMGenerator(model="openai/m").template("ask.j2")

    assert isinstance(wf, ChatWorkflow)


@pytest.mark.any_llm
async def test_generator_response_format_param_parses_output(monkeypatch):
    from giskard.agents.generators import GenerationParams

    wf = _new(
        monkeypatch,
        [(json.dumps({"value": 7}), [])],
        params=GenerationParams(response_format=Answer),
    )

    chat = await wf.chat("go").run()

    assert chat.output == Answer(value=7)


@pytest.mark.any_llm
async def test_new_path_accepts_legacy_messages(monkeypatch):
    from giskard.llm.types import AssistantMessage, UserMessage

    wf = _new(monkeypatch, [("ok", [])])

    chat = await (
        wf.chat(UserMessage(content="hi")).chat(AssistantMessage(content="yo")).run()
    )

    assert [m.role for m in chat.messages] == ["user", "assistant", "assistant"]
    assert content_text(chat.messages[0].content) == "hi"
    assert content_text(chat.messages[1].content) == "yo"


@pytest.mark.any_llm
async def test_new_path_accepts_dict_messages(monkeypatch):
    wf = _new(monkeypatch, [("ok", [])])

    chat = await wf.chat({"role": "user", "content": "hi"}).run()  # type: ignore[arg-type]

    assert chat.messages[0].role == "user"
    assert content_text(chat.messages[0].content) == "hi"


@pytest.mark.any_llm
async def test_generator_response_format_param_retries_invalid_output(monkeypatch):
    from giskard.agents.generators import GenerationParams

    wf = _new(
        monkeypatch,
        [("not json", []), (json.dumps({"value": 3}), [])],
        params=GenerationParams(response_format=Answer),
    )

    chat = await wf.chat("go").run()

    assert chat.output == Answer(value=3)


async def test_workflow_error_message_includes_underlying_cause(start):
    wf = start([("not json", [])])

    with pytest.raises(WorkflowError, match="validation error"):
        await wf.chat("go").with_output(Answer, num_retries=0).run()


@pytest.mark.any_llm
async def test_new_path_accepts_assistant_dict_message(monkeypatch):
    wf = _new(monkeypatch, [("ok", [])])

    chat = await wf.chat({"role": "assistant", "content": "earlier"}).run()  # type: ignore[arg-type]

    assert chat.messages[0].role == "assistant"
    assert content_text(chat.messages[0].content) == "earlier"


@pytest.mark.any_llm
async def test_new_path_coerces_constructor_messages(monkeypatch):
    from giskard.llm.types import UserMessage

    wf = _new(monkeypatch, [("ok", [])])
    wf = ChatWorkflow(generator=wf.generator, messages=[UserMessage(content="hi")])

    chat = await wf.run()

    assert chat.messages[0].role == "user"
    assert content_text(chat.messages[0].content) == "hi"


@pytest.mark.any_llm
async def test_response_format_is_sent_as_json_schema_dict(monkeypatch):
    """A Pydantic class makes the SDK call parse(), which rejects non-strict tools."""
    from any_llm import AnyLLM
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
    )
    from giskard.agents import LLMGenerator
    from giskard.agents.generators import GenerationParams

    class Generic[T](BaseModel):
        value: int

    sent: dict[str, Any] = {}

    class Fake:
        async def acompletion(self, **kwargs):
            sent.update(kwargs)
            return ChatCompletion(
                id="x",
                created=0,
                model="fake",
                object="chat.completion",
                choices=[
                    Choice(
                        index=0,
                        finish_reason="stop",
                        message=ChatCompletionMessage(
                            role="assistant", content=json.dumps({"value": 1})
                        ),
                    )
                ],
            )

    monkeypatch.setattr(AnyLLM, "create", staticmethod(lambda *a, **k: Fake()))
    gen = LLMGenerator(
        model="openai/m", params=GenerationParams(response_format=Generic[int])
    )

    chat = await gen.chat("go").run()

    fmt = sent["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "Generic_int_"
    assert fmt["json_schema"]["schema"] == {
        **Generic[int].model_json_schema(),
        "additionalProperties": False,
    }
    assert chat.output.value == 1  # type: ignore[attr-defined]


@pytest.mark.parametrize("raw", ["", "{}"])
async def test_empty_tool_arguments_run_parameterless_tool(start, raw):
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    chat = (
        await start([(None, [("ping", raw)]), ("ok", [])])
        .chat("go")
        .with_tools(ping)
        .run()
    )

    assert content_text(chat.messages[2].content) == "pong"


async def test_pathologically_nested_tool_arguments_become_tool_error(start):
    deep = "[" * 100_000
    chat = (
        await start([(None, [("double", deep)]), ("ok", [])])
        .chat("go")
        .with_tools(double)
        .run()
    )

    assert chat.messages[2].role == "tool"
    assert not chat.failed


@pytest.mark.parametrize("new", [False, pytest.param(True, marks=pytest.mark.any_llm)])
def test_workflow_json_round_trip_keeps_template_reference(new):
    from giskard.agents.generators import GiskardLLMGenerator
    from giskard.agents.workflow import TemplateReference

    if new:
        from giskard.agents import LLMGenerator

        gen = LLMGenerator(model="openai/m")
    else:
        gen = GiskardLLMGenerator(model="openai/m")
    wf = ChatWorkflow(generator=cast(Any, gen)).template("foo.j2").chat("hi")

    loaded = ChatWorkflow.model_validate_json(wf.model_dump_json())

    assert isinstance(loaded.messages[0], TemplateReference)
    assert loaded.messages[0].template_name == "foo.j2"
    assert getattr(loaded.messages[1], "role") == "user"


@pytest.mark.any_llm
async def test_custom_base_llm_generator_uses_new_chat():
    from any_llm.types.completion import ChatCompletion
    from giskard.agents._v2 import Chat as NewChat
    from giskard.agents._v2.generator import BaseLLMGenerator

    @BaseLLMGenerator.register("custom_test_gen")
    class Custom(BaseLLMGenerator):
        async def complete(
            self, messages, params=None, metadata=None
        ) -> ChatCompletion:
            return ChatCompletion.model_validate(
                {
                    "id": "x",
                    "created": 0,
                    "model": "m",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hi"},
                        }
                    ],
                }
            )

    chat = await ChatWorkflow(generator=Custom()).chat("go").run()  # pyright: ignore[reportArgumentType]

    assert isinstance(chat, NewChat)
    assert chat.last.content == "hi"
