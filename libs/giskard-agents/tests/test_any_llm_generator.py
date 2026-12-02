"""Unit contract suite for ``AnyLLMGenerator``.

Everything goes through ``generator.complete`` against a fake local
OpenAI-compatible server, so no API key or network is needed. Marked
``any_llm`` so it is skipped when the optional ``any-llm`` extra is missing.
"""

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from giskard.agents.errors import ModelRefusalError, WorkflowError
from giskard.agents.generators import BaseGenerator, GenerationParams
from giskard.agents.tools import tool
from giskard.core.messages import judged_text, message_transcript
from giskard.llm.types import (
    AssistantMessage,
    ToolCall,
    ToolCallFunction,
    ToolMessage,
    UserMessage,
)
from pydantic import BaseModel

if TYPE_CHECKING:
    from .conftest import FakeServer

any_llm = pytest.importorskip("any_llm")

from giskard.agents.generators._any_llm_models import (
    split_model as _split_model,  # noqa: E402
)
from giskard.agents.generators.any_llm_generator import (  # noqa: E402
    AnyLLMGenerator,
)

pytestmark = pytest.mark.any_llm


def _completion(
    message: dict[str, Any], finish: str = "stop"
) -> tuple[int, dict[str, Any]]:
    return 200, {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "fake",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", **message},
            }
        ],
    }


@pytest.fixture
def generator(server: "FakeServer") -> AnyLLMGenerator:
    return AnyLLMGenerator(model="openai/fake", api_base=server.url).with_retries(
        3, base_delay=0.001
    )


async def test_plain_completion(server: "FakeServer", generator: AnyLLMGenerator):
    server.replies = [_completion({"content": "hello"})]

    response = await generator.complete([UserMessage(content="hi")])

    assert response.choices[0].message.content == "hello"
    assert server.requests[0]["model"] == "fake"
    assert server.requests[0]["messages"] == [{"role": "user", "content": "hi"}]


async def test_registry_name():
    generator = BaseGenerator.model_validate(
        {"kind": "any_llm", "model": "openai/fake"}
    )
    assert isinstance(generator, AnyLLMGenerator)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("google/gemini-3.5-flash", ("gemini", "gemini-3.5-flash")),
        ("azure/my-deployment", ("azureopenai", "my-deployment")),
        ("azure_ai/gpt-4.1-nano", ("azureopenai", "gpt-4.1-nano")),
        ("anthropic/claude-haiku-4-5", ("anthropic", "claude-haiku-4-5")),
    ],
)
def test_model_alias(model: str, expected: tuple[str, str]):
    assert _split_model(model) == expected


async def test_tool_call_and_replay_with_json_string_arguments(
    server: "FakeServer", generator: AnyLLMGenerator
):
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    server.replies = [
        _completion(
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'},
                    }
                ],
            },
            finish="tool_calls",
        ),
        _completion({"content": "3"}),
    ]
    first = await generator.complete(
        [UserMessage(content="1+2?")], GenerationParams(tools=[add])
    )
    assistant = first.choices[0].message
    assert assistant.tool_calls
    assert assistant.tool_calls[0].function.arguments == {"a": 1, "b": 2}
    sent_tools = server.requests[0]["tools"]
    assert sent_tools[0]["function"]["name"] == "add"

    second = await generator.complete(
        [
            UserMessage(content="1+2?"),
            assistant,
            ToolMessage(content="3", tool_call_id="call_1"),
        ]
    )

    assert second.choices[0].message.content == "3"
    replayed = server.requests[1]["messages"]
    assert replayed[1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1, "b": 2}'
    assert replayed[2] == {"role": "tool", "content": "3", "tool_call_id": "call_1"}


async def test_replay_state_is_passed_back_unchanged(
    server: "FakeServer", generator: AnyLLMGenerator
):
    # The openai route only forwards the "google" namespace; others are any-llm's call.
    msg_state = {"google": {"thought_signature": "sig-abc"}}
    call_state = {"google": {"thought_signature": "ts-xyz"}}
    server.replies = [
        _completion(
            {
                "content": None,
                "extra_content": msg_state,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "extra_content": call_state,
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
            finish="tool_calls",
        ),
        _completion({"content": "done"}),
    ]
    first = await generator.complete([UserMessage(content="go")])
    assistant = first.choices[0].message
    assert assistant.extra_content == msg_state
    assert assistant.tool_calls and assistant.tool_calls[0].extra_content == call_state

    await generator.complete(
        [
            UserMessage(content="go"),
            assistant,
            ToolMessage(content="ok", tool_call_id="call_1"),
        ]
    )

    sent = server.requests[1]["messages"][1]
    assert sent["extra_content"] == msg_state
    assert sent["tool_calls"][0]["extra_content"] == call_state


def test_replay_state_is_excluded_from_legacy_provider_wire():
    message = AssistantMessage(
        content="x",
        extra_content={"a": 1},
        tool_calls=[
            ToolCall(
                id="1",
                function=ToolCallFunction(name="f", arguments={}),
                extra_content={"b": 2},
            )
        ],
    )

    wire = message.model_dump(context={"provider": "openai/chat"})

    assert "extra_content" not in wire
    assert "extra_content" not in wire["tool_calls"][0]


@pytest.mark.parametrize("status", [500, 503, 429])
async def test_transient_errors_are_retried(
    server: "FakeServer", generator: AnyLLMGenerator, status: int
):
    server.replies = [server.error(status, "boom")] * 4 + [
        _completion({"content": "ok"})
    ]
    response = await generator.with_retries(5).complete([UserMessage(content="hi")])
    assert response.choices[0].message.content == "ok"


async def test_retry_policy_is_the_only_retry_layer(
    server: "FakeServer", generator: AnyLLMGenerator
):
    server.replies = [server.error(500, "boom")] * 9

    with pytest.raises(any_llm.ProviderError):
        await generator.with_retries(2, base_delay=0.001).complete(
            [UserMessage(content="hi")]
        )

    assert len(server.requests) == 2  # not 2 x the SDK's own retries


async def test_client_is_reused_across_calls(
    server: "FakeServer", generator: AnyLLMGenerator, monkeypatch: pytest.MonkeyPatch
):
    created: list[Any] = []
    real_create = any_llm.AnyLLM.create

    def create(*args: Any, **kwargs: Any) -> Any:
        created.append(args)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(any_llm.AnyLLM, "create", staticmethod(create))
    server.replies = [_completion({"content": "a"}), _completion({"content": "b"})]

    await generator.complete([UserMessage(content="1")])
    await generator.complete([UserMessage(content="2")])

    assert len(created) == 1


def test_client_is_not_shared_across_event_loops(
    server: "FakeServer", generator: AnyLLMGenerator
):
    # A pool bound to a closed loop fails with "Event loop is closed".
    server.replies = [_completion({"content": "a"}), _completion({"content": "b"})]

    for _ in range(2):
        response = asyncio.run(generator.complete([UserMessage(content="hi")]))
        assert response.choices[0].message.content in {"a", "b"}

    assert len(server.requests) == 2
    assert generator.model_copy(deep=True).model == generator.model


@pytest.mark.parametrize(
    "status, exc_name, message",
    [
        (401, "AuthenticationError", "bad key"),
        (400, "InvalidRequestError", "bad request body"),
    ],
)
async def test_client_errors_surface_unretried_and_unmapped(
    server: "FakeServer",
    generator: AnyLLMGenerator,
    status: int,
    exc_name: str,
    message: str,
):
    server.replies = [server.error(status, message), _completion({"content": "never"})]

    with pytest.raises(getattr(any_llm, exc_name)) as info:
        await generator.complete([UserMessage(content="hi")])

    assert message in str(info.value)
    assert len(server.requests) == 1


def test_retry_predicate():
    from any_llm import (
        AuthenticationError,
        InvalidRequestError,
        ProviderError,
        RateLimitError,
    )
    from any_llm.exceptions import GatewayTimeoutError, UpstreamProviderError

    should_retry = AnyLLMGenerator(model="openai/fake")._create_retry_middleware()
    assert should_retry is not None
    r = should_retry._should_retry
    assert r(RateLimitError())
    assert r(ProviderError(status_code=None))  # timeout / connection error
    assert r(ProviderError(status_code=502))
    assert r(GatewayTimeoutError())
    assert r(UpstreamProviderError())  # HTTP 502 by definition
    assert r(UpstreamProviderError(status_code=503))
    assert not r(UpstreamProviderError(status_code=400))
    assert not r(ProviderError(status_code=418))
    assert not r(AuthenticationError())
    assert not r(InvalidRequestError())
    assert not r(ValueError())


async def test_reasoning_level_is_forwarded_unchanged(
    server: "FakeServer", generator: AnyLLMGenerator
):
    server.replies = [_completion({"content": "ok"})]

    await generator.complete(
        [UserMessage(content="hi")], GenerationParams(reasoning_effort="low")
    )

    assert server.requests[0]["reasoning_effort"] == "low"


async def test_reasoning_level_is_omitted_when_unset(
    server: "FakeServer", generator: AnyLLMGenerator
):
    server.replies = [_completion({"content": "ok"})]

    await generator.complete([UserMessage(content="hi")])

    assert "reasoning_effort" not in server.requests[0]


class Address(BaseModel):
    city: str


class Person(BaseModel):
    name: str
    addresses: list[Address]


async def test_structured_output_with_nested_models(
    server: "FakeServer", generator: AnyLLMGenerator
):
    payload = {"name": "Ada", "addresses": [{"city": "London"}]}
    server.replies = [_completion({"content": json.dumps(payload)})]

    chat = await generator.chat("extract").with_output(Person).run()

    assert chat.output == Person(name="Ada", addresses=[Address(city="London")])
    fmt = server.requests[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert "Address" in json.dumps(fmt["json_schema"]["schema"])


async def test_refusal_is_surfaced_as_refusal_not_parse_error(
    server: "FakeServer", generator: AnyLLMGenerator
):
    server.replies = [
        _completion({"content": None, "refusal": "I can't help with that."})
    ]

    with pytest.raises(WorkflowError) as exc:
        await generator.chat("extract").with_output(Person).run()

    assert isinstance(exc.value.exception, ModelRefusalError)
    assert exc.value.exception.refusal == "I can't help with that."


async def test_reasoning_is_exposed_but_not_judged_or_replayed(
    server: "FakeServer", generator: AnyLLMGenerator
):
    server.replies = [
        _completion({"content": "42", "reasoning": "secret thoughts"}),
        _completion({"content": "ok"}),
    ]

    response = await generator.complete([UserMessage(content="q")])
    message = response.choices[0].message

    assert message.reasoning == "secret thoughts"
    assert judged_text(message) == "42"
    assert "secret thoughts" not in message_transcript(message)

    await generator.complete([UserMessage(content="q"), message])
    assert "secret thoughts" not in json.dumps(server.requests[1]["messages"])


# --- ENG-2249: aliases, azure options, giskard_llm name ---


@pytest.mark.parametrize("prefix", ["google", "azure", "azure_ai", "gemini", "openai"])
def test_alias_resolves_to_a_real_any_llm_provider(prefix: str):
    provider, name = _split_model(f"{prefix}/m")
    assert provider in any_llm.AnyLLM.get_supported_providers()
    assert name == "m"


def test_unknown_prefix_names_supported_ones():
    with pytest.raises(ValueError) as info:
        _split_model("nope/model")
    message = str(info.value)
    assert "nope" in message
    for supported in ("google", "azure_ai", "openai", "gemini"):
        assert supported in message


async def test_azure_ai_alias_routes_to_v1_without_api_version(
    server: "FakeServer", monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("AZURE_AI_API_KEY", "fake-key")
    monkeypatch.setenv("AZURE_AI_ENDPOINT", server.url.removesuffix("/v1"))
    server.replies = [_completion({"content": "ok"})]
    generator = AnyLLMGenerator(model="azure_ai/gpt-4.1-nano")

    response = await generator.complete([UserMessage(content="hi")])

    assert response.choices[0].message.content == "ok"
    assert server.requests[0]["model"] == "gpt-4.1-nano"


@pytest.mark.parametrize(
    "host", ["res.cognitiveservices.azure.com", "res.services.ai.azure.com"]
)
def test_azure_foundry_host_resolves_to_v1_route(host: str):
    from giskard.agents.generators._any_llm_models import client_kwargs

    for base in (f"https://{host}", f"https://{host}/", f"https://{host}/models"):
        assert client_kwargs("azure_ai/x", base, None)["api_base"] == f"https://{host}"


async def test_dated_api_version_warns_and_does_not_fail(
    server: "FakeServer",
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setenv("AZURE_API_KEY", "fake-key")
    server.replies = [_completion({"content": "ok"})]
    generator = AnyLLMGenerator(
        model="azure/dep", api_base=server.url, api_version="2024-10-21"
    )

    with caplog.at_level("WARNING"):
        response = await generator.complete([UserMessage(content="hi")])

    assert response.choices[0].message.content == "ok"
    assert "2024-10-21" in caplog.text


def test_api_version_options():
    from giskard.agents.generators._any_llm_models import client_kwargs

    assert "default_query" not in client_kwargs("azure/x", "http://h", "v1")
    assert client_kwargs("azure/x", "http://h", "preview")["default_query"] == {
        "api-version": "preview"
    }


def test_azure_api_version_env_is_dropped_with_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from giskard.agents.generators._any_llm_models import client_kwargs

    monkeypatch.setenv("AZURE_AI_API_VERSION", "2024-10-21")
    with caplog.at_level("WARNING"):
        kwargs = client_kwargs("azure_ai/x", "http://h", None)
    assert "default_query" not in kwargs and "api_version" not in kwargs
    assert "2024-10-21" in caplog.text


def test_native_azureopenai_api_version_dropped_with_warning(
    caplog: pytest.LogCaptureFixture,
):
    from giskard.agents.generators._any_llm_models import client_kwargs

    with caplog.at_level("WARNING"):
        kwargs = client_kwargs("azureopenai/x", "http://h", "2024-10-21")
    assert "default_query" not in kwargs and "api_version" not in kwargs
    assert "2024-10-21" in caplog.text
    preview = client_kwargs("azureopenai/x", "http://h", "preview")
    assert preview["default_query"] == {"api-version": "preview"}


def test_giskard_llm_name_still_loads_existing_generator():
    from giskard.agents.generators import GiskardLLMGenerator

    generator = BaseGenerator.model_validate(
        {"kind": "giskard_llm", "model": "azure_ai/gpt-4.1-nano"}
    )
    assert isinstance(generator, GiskardLLMGenerator)
