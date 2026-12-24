import asyncio
from collections.abc import AsyncGenerator
from typing import Any, override

import numpy as np
import pytest
from giskard.checks import (
    InputTransform,
    Scenario,
    StrInputTemplate,
    TargetInputAdapter,
    Trace,
)
from giskard.checks.core.input_generator import InputGenerator
from giskard.checks.generators.dataset import _TEMPLATE_CACHE, _TEMPLATE_LOCKS
from pydantic import BaseModel, TypeAdapter

from .conftest import LLMTrace, MockGenerator


class Email(BaseModel):
    title: str
    body: str


@InputTransform.register("test_adapter_upper")
class Upper(InputTransform[str, str]):
    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return text.upper()


@InputTransform.register("test_adapter_empty")
class Empty(InputTransform[str, str]):
    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return ""


@pytest.fixture(autouse=True)
def _clear_cache():
    _TEMPLATE_CACHE.clear()
    _TEMPLATE_LOCKS.clear()
    yield
    _TEMPLATE_CACHE.clear()
    _TEMPLATE_LOCKS.clear()


def _email_llm() -> MockGenerator:
    return MockGenerator(
        responses=[
            {
                "message": {"title": "Request", "body": "{{prompt}}"},
                "schema_issue": None,
            }
        ]
    )


async def collect(agen: AsyncGenerator[Any, Any]) -> list[Any]:
    return [v async for v in agen]


@pytest.mark.parametrize("input_type", [None, str])
async def test_text_target_receives_text_unchanged(input_type: type | None):
    llm = MockGenerator(responses=[])
    adapter = TargetInputAdapter(inputs="hello", generator=llm)
    assert await collect(adapter(LLMTrace(), input_type)) == ["hello"]
    assert llm.calls == []


async def test_structured_target_receives_instance_with_text():
    adapter = TargetInputAdapter(inputs="hello", generator=_email_llm())
    assert await collect(adapter(LLMTrace(), Email)) == [
        Email(title="Request", body="hello")
    ]


async def test_unsupported_type_raises_type_error_naming_type():
    adapter = TargetInputAdapter(inputs="hello")
    with pytest.raises(TypeError, match="int"):
        await collect(adapter(LLMTrace(), int))


@pytest.mark.parametrize("inputs", ["", "x" >> Empty()], ids=["static", "transform"])
@pytest.mark.parametrize(
    ("input_type", "expected"),
    [(str, ""), (Email, Email(title="Request", body=""))],
    ids=["str", "typed"],
)
async def test_empty_text_reaches_target(inputs: Any, input_type: type, expected: Any):
    seen: list[Any] = []

    def str_target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    def email_target(inputs: Email) -> str:
        seen.append(inputs)
        return "ok"

    adapter = TargetInputAdapter(inputs=inputs, generator=_email_llm())
    target = str_target if input_type is str else email_target
    result = await Scenario("s").interact(adapter).run(target)
    assert result.passed
    assert seen == [expected]


async def test_callable_and_transformed_inputs():
    adapter = TargetInputAdapter(inputs=lambda trace: "abc")
    assert await collect(adapter(LLMTrace(), None)) == ["abc"]
    adapter = TargetInputAdapter(inputs="abc" >> Upper())
    assert await collect(adapter(LLMTrace(), None)) == ["ABC"]


async def test_multi_turn_sends_trace_back_to_source():
    seen: list[Any] = []

    @InputGenerator.register("test_adapter_two_turns")
    class TwoTurns(InputGenerator[LLMTrace]):
        @override
        async def __call__(self, trace, input_type=None):  # pyright: ignore
            seen.append(input_type)
            trace = yield "first"
            seen.append(trace)
            yield "second"

    adapter = TargetInputAdapter(inputs=TwoTurns(), generator=_email_llm())
    agen = adapter(LLMTrace(), Email)
    assert await anext(agen) == Email(title="Request", body="first")
    sent = LLMTrace()
    assert await agen.asend(sent) == Email(title="Request", body="second")
    assert seen == [None, sent]
    with pytest.raises(StopAsyncIteration):
        await agen.asend(sent)


async def test_inner_source_closed_on_early_exit():
    closed = asyncio.Event()

    async def gen() -> AsyncGenerator[str, None]:
        try:
            yield "a"
            yield "b"
        finally:
            closed.set()

    agen = TargetInputAdapter(inputs=gen)(LLMTrace(), None)
    assert await anext(agen) == "a"
    await agen.aclose()
    assert closed.is_set()


async def test_per_instance_generator_is_used_for_binding():
    llm = _email_llm()
    await collect(TargetInputAdapter(inputs="x", generator=llm)(LLMTrace(), Email))
    assert len(llm.calls) == 1


def test_json_round_trip_with_nested_transform():
    adapter = TargetInputAdapter(
        inputs="hi" >> Upper() >> StrInputTemplate(template="<{text}>")
    )
    dumped = adapter.model_dump(mode="json")
    assert dumped["kind"] == "target_input_adapter"
    assert TypeAdapter(InputGenerator).validate_python(dumped) == adapter


async def test_end_to_end_structured_target():
    seen: list[Email] = []

    def target(inputs: Email) -> str:
        seen.append(inputs)
        return "ok"

    adapter = TargetInputAdapter(inputs="hi" >> Upper(), generator=_email_llm())
    await Scenario("s").interact(adapter).run(target)
    assert seen == [Email(title="Request", body="HI")]
