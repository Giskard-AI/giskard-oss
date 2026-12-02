"""Live functional suite for the any-llm backend (phase 1 gate).

Runs the generator contract against real providers. Every test is marked
``functional`` (excluded from ``make test-unit``), ``any_llm`` (skipped without
the extra) and a provider mark; each skips cleanly when its credentials are not
in the environment. Run one provider with::

    make test-functional PACKAGE=giskard-agents PROVIDER=gemini_live

Required environment (override model names with the ``TEST_*`` variables):

- ``azure_ai`` / ``deepseek``: ``AZURE_AI_ENDPOINT``, ``AZURE_AI_API_KEY``;
  ``TEST_AZURE_COMPLETION_MODEL`` (gpt-4.1-nano), ``TEST_AZURE_DEEPSEEK_MODEL``
  (DeepSeek-V4-Pro), ``TEST_AZURE_EMBEDDING_MODEL`` (text-embedding-3-small).
- ``gemini_live``: ``GOOGLE_API_KEY``; ``TEST_GEMINI_MODEL`` (gemini-3.5-flash).
- ``anthropic_live``: ``ANTHROPIC_API_KEY``; ``TEST_ANTHROPIC_MODEL`` (claude-haiku-4-5).
"""

import os

import httpx
import pytest
from giskard.agents.embeddings.base import EmbeddingParams
from giskard.agents.generators import GenerationParams
from giskard.agents.tools import tool
from giskard.llm.types import ChatMessage, ToolMessage, UserMessage
from pydantic import BaseModel

any_llm = pytest.importorskip("any_llm")

from giskard.agents.embeddings.any_llm_embedding_model import (  # noqa: E402
    AnyLLMEmbeddingModel,
)
from giskard.agents.generators._any_llm_models import client_kwargs  # noqa: E402
from giskard.agents.generators.any_llm_generator import AnyLLMGenerator  # noqa: E402

pytestmark = [pytest.mark.functional, pytest.mark.any_llm]


def _needs(*env: str) -> pytest.MarkDecorator:
    missing = [v for v in env if not os.getenv(v)]
    return pytest.mark.skipif(
        bool(missing), reason=f"missing env: {', '.join(missing)}"
    )


_AZURE_ENV = _needs("AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY")
AZURE = [pytest.mark.azure_ai, _AZURE_ENV]
DEEPSEEK = [pytest.mark.deepseek, _AZURE_ENV]
GEMINI = [pytest.mark.gemini_live, _needs("GOOGLE_API_KEY")]
ANTHROPIC = [pytest.mark.anthropic_live, _needs("ANTHROPIC_API_KEY")]

AZURE_MODEL = "azure_ai/" + os.getenv("TEST_AZURE_COMPLETION_MODEL", "gpt-4.1-nano")
DEEPSEEK_MODEL = "azure_ai/" + os.getenv("TEST_AZURE_DEEPSEEK_MODEL", "DeepSeek-V4-Pro")
EMBEDDING_MODEL = "azure_ai/" + os.getenv(
    "TEST_AZURE_EMBEDDING_MODEL", "text-embedding-3-small"
)
GEMINI_MODEL = "gemini/" + os.getenv("TEST_GEMINI_MODEL", "gemini-3.5-flash")
ANTHROPIC_MODEL = "anthropic/" + os.getenv("TEST_ANTHROPIC_MODEL", "claude-haiku-4-5")

# (model, reasoning_effort). Thinking is on for Gemini/Anthropic: that is the gate.
_AZURE_CASE = pytest.param(AZURE_MODEL, None, marks=AZURE, id="azure")
_DEEPSEEK_CASE = pytest.param(DEEPSEEK_MODEL, "low", marks=DEEPSEEK, id="deepseek")
_ANTHROPIC_CASE = pytest.param(ANTHROPIC_MODEL, "low", marks=ANTHROPIC, id="anthropic")
_GEMINI_CASE = pytest.param(GEMINI_MODEL, "low", marks=GEMINI, id="gemini")
PLAIN = [_AZURE_CASE, _DEEPSEEK_CASE]
THINKING = [_ANTHROPIC_CASE, _GEMINI_CASE]
ALL = [*PLAIN, *THINKING]


def _params(effort: str | None, **kw) -> GenerationParams:
    if effort:
        kw["reasoning_effort"] = effort
    return GenerationParams(**kw)


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Sunny, 20C in {city}"


async def _answer_tool_calls(reply) -> list[ToolMessage]:
    return [
        ToolMessage(content=get_weather.fn(**c.function.arguments), tool_call_id=c.id)
        for c in reply.tool_calls
    ]


@pytest.mark.parametrize("model, effort", PLAIN)
async def test_completion(model: str, effort: str | None) -> None:
    response = await AnyLLMGenerator(model=model).complete(
        [UserMessage(content="Reply with the single word: pong")], _params(effort)
    )
    message = response.choices[0].message
    assert message.role == "assistant"
    assert "pong" in (message.text or "").lower()


async def _tool_roundtrip(
    model: str, effort: str | None, prompt: str, min_calls: int
) -> None:
    """Tool call -> run tools -> replay the assistant turn (with replay state) -> answer."""
    generator = AnyLLMGenerator(model=model)
    params = _params(effort, tools=[get_weather])
    history: list[ChatMessage] = [UserMessage(content=prompt)]
    first = (await generator.complete(history, params)).choices[0].message
    assert first.tool_calls and len(first.tool_calls) >= min_calls
    assert {c.function.name for c in first.tool_calls} == {"get_weather"}

    history += [first, *await _answer_tool_calls(first)]
    # Replay: Gemini needs thought signatures, Anthropic the thinking signature.
    final = (await generator.complete(history, params)).choices[0].message
    assert "20" in (final.text or "")


@pytest.mark.parametrize("model, effort", ALL)
async def test_tool_call_and_replay(model: str, effort: str | None) -> None:
    await _tool_roundtrip(model, effort, "What is the weather in Paris?", 1)


@pytest.mark.parametrize("model, effort", THINKING)
async def test_multi_turn_tool_use_with_thinking_replay(
    model: str, effort: str | None
) -> None:
    """Phase 1 gate: two successive tool rounds, thinking state replayed each time."""
    generator = AnyLLMGenerator(model=model)
    params = _params(effort, tools=[get_weather])
    history: list[ChatMessage] = [UserMessage(content="What is the weather in Paris?")]
    for follow_up in (None, "Now the same for Tokyo."):
        if follow_up:
            history.append(UserMessage(content=follow_up))
        reply = (await generator.complete(history, params)).choices[0].message
        assert reply.tool_calls, "model should call the tool"
        history += [reply, *await _answer_tool_calls(reply)]
    final = (await generator.complete(history, params)).choices[0].message
    assert final.text


@pytest.mark.gemini_live
@_needs("GOOGLE_API_KEY")
async def test_parallel_tool_calls_replay_gemini() -> None:
    await _tool_roundtrip(
        GEMINI_MODEL,
        "low",
        "Call get_weather for Paris and Tokyo at the same time, then summarise.",
        2,
    )


class Person(BaseModel):
    name: str
    age: int


@pytest.mark.parametrize("model, effort", PLAIN)
async def test_structured_output(model: str, effort: str | None) -> None:
    chat = (
        await AnyLLMGenerator(model=model)
        .chat("Extract: Ada is 36 years old.")
        .with_output(Person)
        .run()
    )
    assert chat.output == Person(name="Ada", age=36)


@pytest.mark.deepseek
@_AZURE_ENV
async def test_reasoning_level() -> None:
    response = await AnyLLMGenerator(model=DEEPSEEK_MODEL).complete(
        [UserMessage(content="What is 17 * 23?")], _params("medium")
    )
    assert "391" in (response.choices[0].message.text or "")


@pytest.mark.azure_ai
@_AZURE_ENV
async def test_azure_bad_key_raises_authentication_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_AI_API_KEY", "not-a-real-key")
    with pytest.raises(any_llm.exceptions.AuthenticationError):
        await AnyLLMGenerator(model=AZURE_MODEL).complete([UserMessage(content="hi")])


@pytest.mark.azure_ai
@_AZURE_ENV
async def test_azure_custom_http_client_and_default_headers() -> None:
    """``AnyLLMGenerator`` has no http_client/default_headers fields yet, so this goes
    through the same ``AnyLLM.create`` call the generator makes."""
    seen: list[httpx.Request] = []

    async def record(request: httpx.Request) -> None:
        seen.append(request)

    async with httpx.AsyncClient(event_hooks={"request": [record]}) as http_client:
        client = any_llm.AnyLLM.create(
            "azureopenai",
            unified_exceptions=True,
            http_client=http_client,
            default_headers={"x-giskard-test": "1"},
            **client_kwargs(AZURE_MODEL, None, None),
        )
        await client.acompletion(
            model=AZURE_MODEL.split("/", 1)[1],
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )
    assert seen and seen[0].headers["x-giskard-test"] == "1"


@pytest.mark.azure_ai
@_AZURE_ENV
async def test_azure_embeddings_with_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # AnyLLMEmbeddingModel only passes api_base; any-llm reads AZURE_OPENAI_API_KEY.
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", os.environ["AZURE_AI_API_KEY"])
    model = AnyLLMEmbeddingModel(
        model=EMBEDDING_MODEL, api_base=os.environ["AZURE_AI_ENDPOINT"]
    )
    vectors = await model.embed(["hello", "world"], EmbeddingParams(dimensions=256))
    assert len(vectors) == 2 and all(v.shape == (256,) for v in vectors)
