"""Functional tests for ``LLMGenerator`` (any-llm path) against real providers.

Design principle (same as giskard-llm): every test must work with the weakest
model available, so assertions are on structure, not on wording.
Run with ``make test-functional PACKAGE=giskard-agents``.
"""

import asyncio
import os
import threading
import time
from typing import Any

import pytest

# Collected even with -m "not functional", so skip the module without the extra.
exceptions = pytest.importorskip("any_llm.exceptions")
ChatCompletion = pytest.importorskip("any_llm.types.completion").ChatCompletion
AuthenticationError = exceptions.AuthenticationError
ModelNotFoundError = exceptions.ModelNotFoundError

from giskard.agents import LLMGenerator, tool  # noqa: E402
from giskard.agents._v2.chat import InputMessage  # noqa: E402
from giskard.agents.generators import GenerationParams  # noqa: E402
from giskard.agents.generators.middleware import CompletionMiddleware  # noqa: E402
from pydantic import BaseModel  # noqa: E402

pytestmark = [pytest.mark.functional, pytest.mark.any_llm]


def _azure_kwargs() -> dict[str, Any]:
    base = os.getenv("AZURE_API_BASE")
    key = os.getenv("AZURE_API_KEY")
    if base is None or key is None:
        pytest.skip("AZURE_API_KEY / AZURE_API_BASE not set")
    # any-llm's azureopenai provider reads AZURE_OPENAI_API_KEY.
    os.environ.setdefault("AZURE_OPENAI_API_KEY", key)
    os.environ.setdefault("AZURE_OPENAI_ENDPOINT", base.rstrip("/") + "/openai/v1/")
    return {}


def _anthropic_kwargs() -> dict[str, Any]:
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    return {}


_PROVIDERS = {
    "anthropic": (
        os.getenv("TEST_ANY_LLM_ANTHROPIC_MODEL", "anthropic/claude-haiku-5-5"),
        _anthropic_kwargs,
    ),
    "azureopenai": (
        os.getenv("TEST_ANY_LLM_AZURE_MODEL", "azureopenai/gpt-4.1-nano"),
        _azure_kwargs,
    ),
}


@pytest.fixture(params=list(_PROVIDERS))
def make_generator(request):
    model, kwargs = _PROVIDERS[request.param]
    extra = kwargs()

    def make(**overrides: Any) -> LLMGenerator:
        params = GenerationParams(max_tokens=300, **overrides)
        return LLMGenerator(model=model, params=params, **extra)

    return make


def _user(text: str) -> InputMessage:
    return InputMessage(role="user", content=text)


async def test_complete(make_generator):
    response = await make_generator().complete([_user("Reply with: ok")])

    assert response.choices[0].message.content
    assert response.usage and response.usage.total_tokens > 0


async def test_chat_keeps_history(make_generator):
    generator = make_generator()
    first = await generator.chat("My codeword is PINEAPPLE. Just say noted.").run()
    workflow = generator.template_workflow().model_copy(
        update={"messages": list(first.messages)}
    )
    second = await workflow.chat("My codeword? One word.").run()

    assert [m.role for m in second.messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "PINEAPPLE" in second.transcript.upper()


async def test_structured_output(make_generator):
    class Capital(BaseModel):
        city: str
        country: str

    chat = (
        await make_generator(response_format=Capital).chat("Capital of France?").run()
    )

    assert isinstance(chat.output, Capital)


async def test_tool_call_round_trip(make_generator):
    @tool
    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return "sunny"

    generator = make_generator()
    messages: list[Any] = [_user("What's the weather in Paris? Use the tool.")]
    first = await generator.complete(messages, GenerationParams(tools=[get_weather]))
    call = first.choices[0].message.tool_calls
    assert call

    messages += [
        first.choices[0].message,
        InputMessage(role="tool", tool_call_id=call[0].id, content="sunny"),
    ]
    second = await generator.complete(messages, GenerationParams(tools=[get_weather]))

    assert second.choices[0].message.content


async def test_unknown_model_raises_unified_error(make_generator):
    generator = make_generator()
    generator.model = generator.model.split("/")[0] + "/does-not-exist"

    with pytest.raises(ModelNotFoundError):
        await generator.complete([_user("hi")])


async def test_bad_api_key_raises_unified_error(monkeypatch):
    if not os.getenv("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    monkeypatch.setenv(
        "ANTHROPIC_API_KEY", "sk-ant-invalid"
    )  # pragma: allowlist secret

    with pytest.raises(AuthenticationError):
        await LLMGenerator(model=_PROVIDERS["anthropic"][0]).complete([_user("hi")])


async def test_concurrent_calls_share_one_client(make_generator):
    generator = make_generator()

    results = await asyncio.gather(
        *(generator.complete([_user(f"Say {i}")]) for i in range(10))
    )

    assert all(r.choices[0].message.content for r in results)
    assert len(generator._clients) == 1


async def test_generator_reused_across_event_loops(make_generator):
    generator = make_generator()
    errors: list[BaseException] = []

    def work() -> None:
        try:
            asyncio.run(generator.complete([_user("Say ok")]))
        except BaseException as exc:  # noqa: BLE001, surfaced via the assert below
            errors.append(exc)

    for _ in range(2):
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()

    assert not errors


async def test_rate_limiter_spaces_concurrent_calls(make_generator):
    from giskard.core import MinIntervalRateLimiter

    generator = make_generator().with_rate_limiter(
        MinIntervalRateLimiter(min_interval=0.3)
    )

    start = time.monotonic()
    await asyncio.gather(*(generator.complete([_user("Say ok")]) for _ in range(4)))

    # 4 calls need 3 intervals; allow some slack for clock granularity.
    assert time.monotonic() - start >= 0.8


_seen: list[tuple[type, type]] = []


@CompletionMiddleware.register("functional_any_llm_spy")
class _Spy(CompletionMiddleware):
    async def call(self, messages, params, metadata, next_fn):
        response = await next_fn(messages, params, metadata)
        _seen.append((type(messages[0]), type(response)))
        return response


async def test_middleware_wraps_real_call(make_generator):
    _seen.clear()
    generator = make_generator().model_copy(update={"middlewares": [_Spy()]})
    await generator.complete([_user("Say ok")])

    assert _seen == [(InputMessage, ChatCompletion)]
