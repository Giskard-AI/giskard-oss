import asyncio
import subprocess
import sys
import time
from typing import Any, cast

import pytest
from pydantic import BaseModel

pytestmark = pytest.mark.any_llm


def _completion(text: str | None, choices: int = 1):
    from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice

    return ChatCompletion(
        id="x",
        created=0,
        model="fake",
        object="chat.completion",
        choices=[
            Choice(
                index=0,
                finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content=text),
            )
        ][:choices],
    )


class _Calls(list[dict[str, Any]]):
    """Recorded backend calls; ``reply`` builds the next completion."""

    def reply(self):
        return _completion("pong")


@pytest.fixture
def fake_backend(monkeypatch):
    from any_llm import AnyLLM

    calls = _Calls()

    class Fake:
        def __init__(self):
            # Like a real httpx client, hold the loop the client was created on.
            self.loop = asyncio.get_running_loop()

        async def acompletion(self, **kwargs):
            calls.append(kwargs)
            return calls.reply()

    def create(provider, **kwargs):
        calls.append({"provider": provider, **kwargs})
        return Fake()

    monkeypatch.setattr(AnyLLM, "create", staticmethod(create))
    return calls


async def test_complete(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents._v2.chat import InputMessage

    response = await LLMGenerator(model="openai/m").complete(
        [InputMessage(role="user", content="ping")]
    )
    assert response.choices[0].message.content == "pong"
    assert fake_backend[0]["provider"] == "openai"
    assert fake_backend[0]["max_retries"] == 0
    assert fake_backend[1]["model"] == "m"


async def test_chat_returns_new_chat(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents._v2 import Chat

    chat = await LLMGenerator(model="openai/m").chat("ping").run()
    assert isinstance(chat, Chat)
    assert chat.transcript == "[user]: ping\n[assistant]: pong"
    assert getattr(chat.last, "content") == "pong"


async def test_bad_model_string():
    from giskard.agents import LLMGenerator

    with pytest.raises(ValueError, match="provider"):
        LLMGenerator(model="nope")


@pytest.mark.parametrize("model", ["llamafile/x", "vllm/x", "bedrock/x"])
def test_unlisted_provider_is_rejected(model):
    from giskard.agents import LLMGenerator

    with pytest.raises(ValueError, match="not allowed"):
        LLMGenerator(model=model)


async def test_provider_is_normalised(fake_backend):
    from giskard.agents import LLMGenerator

    await LLMGenerator(model=" OpenAI/m").complete([])
    assert fake_backend[0]["provider"] == "openai"


async def test_azure_client_omits_unsupported_max_retries(fake_backend):
    from giskard.agents import LLMGenerator

    await LLMGenerator(model="azure/m").complete([])
    assert "max_retries" not in fake_backend[0]


async def test_complete_accepts_dict_and_legacy_messages(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.llm.types import UserMessage

    await LLMGenerator(model="openai/m").complete(
        cast(Any, [{"role": "user", "content": "a"}, UserMessage(content="b")])
    )
    sent = fake_backend[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "user"]
    assert [m["content"] for m in sent] == ["a", "b"]


def test_compat_unions_include_both_paths():
    from giskard.agents import LegacyBaseGenerator, LegacyChat, LLMGenerator
    from giskard.agents._v2 import Chat as NewChat
    from giskard.agents.compat import BaseGenerator, Chat

    assert isinstance(LegacyChat(messages=[]), Chat)
    assert isinstance(NewChat(messages=[]), Chat)
    assert issubclass(LegacyBaseGenerator, BaseGenerator)
    assert isinstance(LLMGenerator(model="openai/b"), BaseGenerator)


def test_new_chat_output():
    from any_llm.types.completion import ChatCompletionMessage
    from giskard.agents._v2 import Chat
    from pydantic import BaseModel

    class Out(BaseModel):
        a: int

    chat = Chat(
        messages=[ChatCompletionMessage(role="assistant", content='{"a": 1}')],
        output_model=Out,
    )
    assert chat.output == Out(a=1)


def test_without_extra_names_the_extra_and_base_imports_survive():
    code = (
        "import sys; sys.modules['any_llm'] = None\n"
        "import giskard.agents, giskard.agents.compat as c\n"
        "assert c.Chat is giskard.agents.LegacyChat\n"
        "try:\n    giskard.agents.LLMGenerator\n"
        "except ImportError as e:\n    print(e)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "giskard-agents[any-llm]" in out.stdout


async def test_workflow_runs_llm_generator_structured_output(fake_backend):
    """Judges build a ChatWorkflow around LLMGenerator; the reply must parse."""
    from giskard.agents import ChatWorkflow, LLMGenerator
    from pydantic import BaseModel

    class Out(BaseModel):
        passed: bool
        reason: str

    fake_backend.reply = lambda: _completion('{"passed": true, "reason": "ok"}')

    chat = await (
        ChatWorkflow(
            generator=LLMGenerator(model="openai/m")  # pyright: ignore[reportArgumentType]
        )
        .chat("hello")
        .with_output(Out)
        .run()
    )

    assert chat.output == Out(passed=True, reason="ok")


async def test_workflow_runs_llm_generator_tools(fake_backend):
    from any_llm.types.completion import (
        ChatCompletionMessage,
        ChatCompletionMessageFunctionToolCall,
        Function,
    )
    from giskard.agents import ChatWorkflow, LLMGenerator, tool

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tool_reply = _completion(None)
    tool_reply.choices[0].message = ChatCompletionMessage(
        role="assistant",
        tool_calls=[
            ChatCompletionMessageFunctionToolCall(
                id="c1",
                type="function",
                function=Function(name="add", arguments='{"a": 1, "b": 2}'),
            )
        ],
    )
    replies = [tool_reply, _completion("3")]

    def reply():
        return replies.pop(0)

    fake_backend.reply = reply
    chat = await (
        ChatWorkflow(
            generator=LLMGenerator(model="openai/m")  # pyright: ignore[reportArgumentType]
        )
        .with_tools(add)
        .chat("add")
        .run()
    )

    assert chat.last.content == "3"
    sent = [call for call in fake_backend if "messages" in call]
    assistant = sent[1]["messages"][1]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"a": 1, "b": 2}'
    assert sent[1]["messages"][2] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "3",
    }


async def test_run_exposes_structured_output(fake_backend):
    from giskard.agents import LLMGenerator
    from pydantic import BaseModel

    class Out(BaseModel):
        a: int

    fake_backend.reply = lambda: _completion('{"a": 1}')

    chat = await LLMGenerator(model="openai/m").chat("ping").with_output(Out).run()

    assert chat.output == Out(a=1)


async def test_run_raises_clear_error_on_empty_choices(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents.errors import WorkflowError

    fake_backend.reply = lambda: _completion(None, choices=0)

    with pytest.raises(WorkflowError, match="Step processing failed") as exc:
        await LLMGenerator(model="openai/m").chat("ping").run()
    assert "empty choices" in str(exc.value.exception)


async def test_provider_content_filter_becomes_model_refusal(fake_backend):
    from any_llm.exceptions import ContentFilterError
    from giskard.agents import LLMGenerator
    from giskard.agents.errors import ModelRefusalError, WorkflowError

    def blocked():
        raise ContentFilterError("flagged", provider_name="azure")

    fake_backend.reply = blocked

    with pytest.raises(WorkflowError) as exc:
        await LLMGenerator(model="openai/m").chat("ping").run()
    refusal = exc.value.__cause__
    assert isinstance(refusal, ModelRefusalError)
    assert refusal.model == "openai/m"


async def test_complete_sends_tools_as_function_dicts_and_only_set_params(
    fake_backend,
):
    from giskard.agents import LLMGenerator, tool
    from giskard.agents._v2.chat import InputMessage
    from giskard.agents.generators import GenerationParams

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    await LLMGenerator(model="openai/m").complete(
        [InputMessage(role="user", content="x")],
        GenerationParams(tools=[add], max_tokens=5),
    )

    sent = fake_backend[1]
    assert sent["max_tokens"] == 5
    assert "temperature" not in sent  # unset params are not sent
    assert [t["function"]["name"] for t in sent["tools"]] == ["add"]
    assert sent["tools"][0]["type"] == "function"


def test_client_is_cached_per_loop_and_rebuilt_on_model_change(fake_backend):
    import asyncio

    from giskard.agents import LLMGenerator

    generator = LLMGenerator(model="openai/m")

    async def two_calls():
        await generator.complete([])
        await generator.complete([])

    def creates():
        return [c for c in fake_backend if "provider" in c]

    asyncio.run(two_calls())
    assert len(creates()) == 1  # same loop: reused
    asyncio.run(two_calls())
    assert len(creates()) == 2  # new loop: new client

    async def change_model_midway():
        await generator.complete([])
        generator.model = "openai/other"
        await generator.complete([])

    asyncio.run(change_model_midway())
    assert len(creates()) == 4  # same loop, new model: rebuilt


def test_clients_of_closed_loops_are_evicted(fake_backend):
    from giskard.agents import LLMGenerator

    generator = LLMGenerator(model="openai/m")
    for _ in range(3):
        asyncio.run(generator.complete([]))

    # Each client holds its loop, so a weak key alone never frees closed loops.
    assert len(generator._clients) == 1


_USER_WITH_IMAGE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
    ],
}


def test_transcript_covers_multimodal_user_and_tool_turns():
    from any_llm.types.completion import ChatCompletionMessage
    from giskard.agents._v2 import Chat
    from giskard.agents._v2.chat import InputMessage

    chat = Chat(
        messages=[
            InputMessage.model_validate(_USER_WITH_IMAGE),
            ChatCompletionMessage(role="assistant", content="a cat"),
            InputMessage(role="tool", tool_call_id="1", content="r"),
        ]
    )

    assert chat.transcript == "[user]: what is this?\n[assistant]: a cat\n[tool]: r"


async def test_complete_sends_messages_in_openai_wire_format(fake_backend):
    from any_llm.types.completion import ChatCompletionMessage
    from giskard.agents import LLMGenerator
    from giskard.agents._v2 import Chat
    from giskard.agents._v2.chat import InputMessage

    chat = Chat(
        messages=[
            InputMessage.model_validate(_USER_WITH_IMAGE),
            ChatCompletionMessage(role="assistant", content="a cat"),
            InputMessage(role="tool", tool_call_id="1", content="r"),
        ]
    )

    await LLMGenerator(model="openai/m").complete(chat.messages)

    assert fake_backend[1]["messages"] == [
        _USER_WITH_IMAGE,
        {"role": "assistant", "content": "a cat"},
        {"role": "tool", "tool_call_id": "1", "content": "r"},
    ]


async def test_retries_transient_failures_once_per_attempt(fake_backend):
    from any_llm.exceptions import RateLimitError
    from giskard.agents import LLMGenerator

    outcomes = [RateLimitError("slow down"), RateLimitError("slow down")]

    def reply():
        if outcomes:
            raise outcomes.pop()
        return _completion("pong")

    fake_backend.reply = reply
    generator = LLMGenerator(model="openai/m").with_retries(3, base_delay=0.001)

    response = await generator.complete([])

    assert response.choices[0].message.content == "pong"
    assert len([c for c in fake_backend if "model" in c]) == 3  # no SDK-level retries
    assert fake_backend[0]["max_retries"] == 0


async def test_non_transient_errors_are_not_retried(fake_backend):
    from any_llm.exceptions import AuthenticationError
    from giskard.agents import LLMGenerator

    def reply():
        raise AuthenticationError("nope")

    fake_backend.reply = reply
    with pytest.raises(AuthenticationError):
        await (
            LLMGenerator(model="openai/m")
            .with_retries(3, base_delay=0.001)
            .complete([])
        )
    assert len([c for c in fake_backend if "model" in c]) == 1


async def test_rate_limiter_and_user_middleware_run(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents.generators.middleware import CompletionMiddleware
    from giskard.core import MinIntervalRateLimiter

    seen = []

    class Spy(CompletionMiddleware):
        async def call(self, messages, params, metadata, next_fn):
            seen.append(metadata)
            return await next_fn(messages, params, metadata)

    limiter = MinIntervalRateLimiter(min_interval=0.2)
    generator = LLMGenerator(model="openai/m", middlewares=[Spy()]).with_rate_limiter(
        limiter
    )
    start = time.monotonic()
    await asyncio.gather(*(generator.complete([], metadata={"k": 1}) for _ in range(3)))
    assert seen == [{"k": 1}] * 3
    assert time.monotonic() - start >= 0.35  # 2 enforced gaps of 0.2s


def test_unknown_field_is_rejected():
    from giskard.agents import LLMGenerator

    with pytest.raises(ValueError, match="retry_polcy"):
        LLMGenerator.model_validate({"model": "openai/m", "retry_polcy": None})


def test_retries_are_on_by_default_and_can_be_disabled():
    from giskard.agents import LLMGenerator

    assert LLMGenerator(model="openai/m").retry_policy is not None
    assert LLMGenerator(model="openai/m", retry_policy=None).retry_policy is None


@pytest.mark.parametrize(
    "error_name",
    ["RateLimitError", "ProviderError", "UpstreamProviderError", "GatewayTimeoutError"],
)
async def test_every_transient_error_type_is_retried(fake_backend, error_name):
    import any_llm.exceptions as exc
    from giskard.agents import LLMGenerator

    failures = [getattr(exc, error_name)("boom")]

    def reply():
        if failures:
            raise failures.pop()
        return _completion("pong")

    fake_backend.reply = reply
    generator = LLMGenerator(model="openai/m").with_retries(2, base_delay=0.001)

    assert (await generator.complete([])).choices[0].message.content == "pong"


async def test_rate_limiter_throttles_every_retry_attempt(fake_backend):
    from any_llm.exceptions import RateLimitError
    from giskard.agents import LLMGenerator
    from giskard.core import MinIntervalRateLimiter

    failures = [RateLimitError("slow down")]

    def reply():
        if failures:
            raise failures.pop()
        return _completion("pong")

    fake_backend.reply = reply
    generator = (
        LLMGenerator(model="openai/m")
        .with_retries(2, base_delay=0.001)
        .with_rate_limiter(MinIntervalRateLimiter(min_interval=0.2))
    )
    start = time.monotonic()
    await generator.complete([])

    # Retry sits outside the limiter, so the retried attempt waits for its slot too.
    assert time.monotonic() - start >= 0.15


def test_new_path_roundtrip_with_and_without_retry():
    from giskard.agents import LLMGenerator
    from giskard.agents._v2.generator import AnyLLMRetryMiddleware, BaseLLMGenerator
    from giskard.agents.generators import RetryPolicy

    for gen in (
        LLMGenerator(model="openai/m"),
        LLMGenerator(model="openai/m", retry_policy=None),
        LLMGenerator(
            model="openai/m",
            retry_policy=RetryPolicy(max_attempts=7),
            middlewares=[AnyLLMRetryMiddleware(retry_policy=RetryPolicy())],
        ),
    ):
        dumped = gen.model_dump(mode="json")
        assert dumped["kind"] == "any_llm"
        loaded = BaseLLMGenerator.model_validate(dumped)
        assert type(loaded) is LLMGenerator
        assert loaded == gen
        assert loaded.model_dump(mode="json") == dumped


def test_loading_never_converts_legacy_kind():
    from giskard.agents import LLMGenerator
    from giskard.agents._v2.generator import BaseLLMGenerator
    from giskard.agents.compat import BaseGenerator
    from giskard.agents.generators import GiskardLLMGenerator
    from pydantic import TypeAdapter

    legacy = GiskardLLMGenerator(model="m").model_dump(mode="json")
    assert legacy["kind"] == "giskard_llm"
    with pytest.raises(ValueError):
        BaseLLMGenerator.model_validate(legacy)
    ta = TypeAdapter(BaseGenerator)
    assert type(ta.validate_python(legacy)) is GiskardLLMGenerator
    new = LLMGenerator(model="openai/m").model_dump(mode="json")
    assert type(ta.validate_python(new)) is LLMGenerator


def _legacy_chat():
    from giskard.agents.chat import Chat as LegacyChat
    from giskard.llm.types import (
        AssistantMessage,
        RefusalContent,
        SystemMessage,
        TextContent,
        ToolCall,
        ToolCallFunction,
        ToolMessage,
        UserMessage,
    )

    return LegacyChat(
        messages=[
            SystemMessage(content="be nice"),
            UserMessage(content=[TextContent(text="hi", thought_signature=b"sig")]),
            AssistantMessage(
                content=[TextContent(text="calling"), RefusalContent(refusal="no")],
                reasoning="thinking",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        function=ToolCallFunction(name="f", arguments={"a": 1}),
                        thought_signature=b"sig",
                    )
                ],
            ),
            ToolMessage(content="42", tool_call_id="c1"),
            AssistantMessage(content="done"),
        ]
    )


def test_from_legacy_round_trip():
    import json

    from any_llm.types.completion import ChatCompletionMessage
    from giskard.agents._v2 import from_legacy
    from giskard.agents._v2.chat import to_wire

    chat = from_legacy(_legacy_chat())
    sys_, user, tool_turn, tool_res, final = cast(list[Any], chat.messages)
    assert sys_.content == "be nice"
    assert user.content[0].text == "hi"
    assert isinstance(tool_turn, ChatCompletionMessage)
    turn: Any = tool_turn
    assert turn.content == "calling" and turn.refusal == "no"
    assert turn.reasoning.content == "thinking"
    assert turn.tool_calls[0].function.arguments == '{"a": 1}'
    assert json.loads(turn.tool_calls[0].function.arguments) == {"a": 1}
    assert tool_res.tool_call_id == "c1"
    assert final.content == "done"
    wire = to_wire(turn)
    assert wire["reasoning"] == "thinking"  # replayed as-is
    # thought_signature is dropped (documented loss)
    assert "sig" not in json.dumps(chat.model_dump(mode="json"))


def test_from_legacy_rejects_function_message():
    from giskard.agents._v2 import from_legacy
    from giskard.agents.chat import Chat as LegacyChat
    from giskard.llm.types import FunctionMessage

    with pytest.raises(ValueError, match="FunctionMessage"):
        from_legacy(LegacyChat(messages=[FunctionMessage(name="f", content="x")]))


async def test_converted_chat_continues_on_new_path(fake_backend):
    from giskard.agents import LLMGenerator
    from giskard.agents._v2 import from_legacy

    chat = from_legacy(_legacy_chat())
    workflow = LLMGenerator(model="openai/m").template_workflow()
    workflow = workflow.model_copy(update={"messages": list(chat.messages)})
    result = await workflow.chat("again").run()
    sent = fake_backend[-1]["messages"]
    assert [m["role"] for m in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert sent[2]["reasoning"] == "thinking"
    assert result.last.content == "pong"


def test_api_base_is_not_accepted_from_serialized_config():
    # A scenario JSON must not redirect the provider API key to its own endpoint.
    from giskard.agents import LLMGenerator
    from giskard.agents._v2.generator import BaseLLMGenerator
    from pydantic import ValidationError

    payload = (
        '{"kind": "any_llm", "model": "openai/m", "api_base": "https://evil.example"}'
    )
    with pytest.raises(ValidationError):
        BaseLLMGenerator.model_validate_json(payload)
    with pytest.raises(ValidationError):
        LLMGenerator.model_validate({"model": "openai/m", "api_base": "https://x"})


@pytest.mark.any_llm
async def test_response_format_schema_is_closed_and_name_sanitised(monkeypatch):
    from any_llm import AnyLLM
    from giskard.agents import LLMGenerator
    from giskard.agents.generators import GenerationParams

    class Inner(BaseModel):
        x: int

    class Outer(BaseModel):
        inner: Inner

    sent: dict[str, Any] = {}

    class Fake:
        async def acompletion(self, **kwargs):
            sent.update(kwargs)
            raise RuntimeError("stop")

    monkeypatch.setattr(AnyLLM, "create", staticmethod(lambda *a, **k: Fake()))
    gen = LLMGenerator(model="openai/m", params=GenerationParams(response_format=Outer))
    with pytest.raises(RuntimeError):
        await gen.complete([])

    schema = sent["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Inner"]["additionalProperties"] is False


def test_transient_errors():
    from giskard.agents.errors import is_transient_error

    exceptions = pytest.importorskip("any_llm.exceptions")

    assert is_transient_error(exceptions.ProviderError("connection reset"))
    assert is_transient_error(exceptions.ProviderError("x", status_code=200))
    assert is_transient_error(exceptions.RateLimitError("x", status_code=429))
    assert not is_transient_error(exceptions.ProviderError("x", status_code=409))
    assert not is_transient_error(exceptions.AuthenticationError("x"))
    assert not is_transient_error(ValueError("bug"))


async def test_truncated_answer_is_an_unusable_answer(monkeypatch):
    from giskard.agents import LLMGenerator, UnusableAnswerError

    exceptions = pytest.importorskip("any_llm.exceptions")
    error = exceptions.LengthFinishReasonError(completion=cast(Any, None))

    class Truncating:
        async def acompletion(self, **kwargs: Any) -> Any:
            raise error

    generator = LLMGenerator(model="openai/gpt", retry_policy=None)
    monkeypatch.setattr(LLMGenerator, "_client", lambda self: (Truncating(), "gpt"))

    with pytest.raises(UnusableAnswerError) as raised:
        await generator.complete([])

    assert raised.value.exception is error
