"""Token usage aggregation on ``SuiteResult``."""

import json
from collections.abc import Sequence
from io import StringIO
from typing import Any, override
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from giskard.agents import BaseGenerator, BaseSOM, GenerationParams, SOMResponse
from giskard.agents.embeddings.base import BaseEmbeddingModel, EmbeddingParams
from giskard.checks import (
    Equals,
    LLMJudge,
    Scenario,
    SemanticSimilarity,
    SOMJudge,
    Suite,
    from_fn,
)
from giskard.checks.core.result import SuiteResult
from giskard.checks.generators.base import LLMGenerator
from giskard.llm.types import (
    AssistantMessage,
    ChatMessage,
    Choice,
    CompletionResponse,
    Usage,
)
from rich.console import Console


class UsageReportingGenerator(BaseGenerator):
    """Replays canned responses and reports the configured usage per call."""

    responses: list[str]
    usages: list[Usage | None]
    calls: int = 0

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        index = self.calls
        self.calls += 1
        usage = self.usages[index] if index < len(self.usages) else None
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=self.responses[index]),
                    finish_reason="stop",
                    index=0,
                )
            ],
            usage=usage,
        )


class UsageReportingSOM(BaseSOM):
    """SOM that reports usage, to prove SOM calls are not aggregated."""

    _calls: int = 0

    @override
    async def predict(
        self,
        messages: Sequence[ChatMessage],
        question: str,
        *,
        timeout: float | int | None = None,
    ) -> SOMResponse:
        self._calls += 1
        return SOMResponse(
            model=self.model,
            probability=0.9,
            usage=Usage(input_tokens=100, output_tokens=50, total_tokens=150),
        )


class UsageReportingEmbeddingModel(BaseEmbeddingModel):
    """Embedding model whose calls must not reach the token total."""

    @override
    async def _embed(
        self, texts: list[str], params: EmbeddingParams | None = None
    ) -> list[np.ndarray]:
        return [np.array([1.0, 0.0, 0.0]) for _ in texts]


def _verdict(passed: bool = True) -> str:
    return json.dumps({"passed": passed, "reason": "ok"})


def _judge(usage: Usage | None) -> LLMJudge[Any, Any, Any]:
    generator = UsageReportingGenerator(responses=[_verdict()], usages=[usage])
    return LLMJudge(prompt="Is the answer correct?", generator=generator)


def _render(result: Any) -> str:
    buffer = StringIO()
    console = Console(file=buffer, width=400, force_terminal=False)
    result.print_report(console=console)
    return buffer.getvalue()


async def test_suite_usage_sums_judge_completions():
    scenario = (
        Scenario("judged")
        .interact("hello")
        .check(_judge(Usage(input_tokens=10, output_tokens=5, total_tokens=15)))
    )
    suite = Suite(name="usage_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(verbose=False)

    assert result.usage == Usage(input_tokens=10, output_tokens=5, total_tokens=15)


async def test_suite_usage_sums_concurrent_scenarios_into_one_total():
    suite = Suite(name="parallel_usage", target=lambda inputs: inputs)
    for name, usage in (
        ("first", Usage(input_tokens=10, output_tokens=5, total_tokens=15)),
        ("second", Usage(input_tokens=20, output_tokens=7, total_tokens=27)),
    ):
        suite.append(
            Scenario(name).interact("hello").check(_judge(usage))  # noqa: B023
        )

    result = await suite.run(parallel=True, verbose=False)

    assert result.usage == Usage(input_tokens=30, output_tokens=12, total_tokens=42)


async def test_suite_usage_includes_input_generator_calls():
    generator = UsageReportingGenerator(
        responses=[
            json.dumps({"goal_reached": False, "message": "generated input"}),
            json.dumps({"goal_reached": True}),
        ],
        usages=[
            Usage(input_tokens=6, output_tokens=4, total_tokens=10),
            Usage(input_tokens=1, output_tokens=1, total_tokens=2),
        ],
    )
    scenario = Scenario("generated").interact(
        LLMGenerator(prompt="Ask a question.", generator=generator)
    )
    suite = Suite(name="generator_usage", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(verbose=False)

    assert generator.calls == 2
    assert result.usage == Usage(input_tokens=7, output_tokens=5, total_tokens=12)


async def test_suite_usage_stays_zero_without_llm_calls():
    suite = Suite(name="plain_suite", target=lambda inputs: inputs)
    suite.append(
        Scenario("plain")
        .interact("hello")
        .check(Equals(expected_value="hello", target_key="trace.last.outputs"))
    )

    result = await suite.run(verbose=False)

    assert result.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)
    assert "tokens:" not in _render(result)


async def test_suite_usage_ignores_completions_without_usage():
    scenario = Scenario("no_usage").interact("hello").check(_judge(None))
    suite = Suite(name="no_usage_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(verbose=False)

    assert result.passed_count == 1
    assert result.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)


async def test_suite_usage_resets_between_runs():
    generator = UsageReportingGenerator(
        responses=[_verdict(), _verdict()],
        usages=[
            Usage(input_tokens=3, output_tokens=1, total_tokens=4),
            Usage(input_tokens=8, output_tokens=2, total_tokens=10),
        ],
    )
    scenario = (
        Scenario("rerun")
        .interact("hello")
        .check(LLMJudge(prompt="Is the answer correct?", generator=generator))
    )
    suite = Suite(name="rerun_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    first = await suite.run(verbose=False)
    second = await suite.run(verbose=False)

    assert first.usage == Usage(input_tokens=3, output_tokens=1, total_tokens=4)
    assert second.usage == Usage(input_tokens=8, output_tokens=2, total_tokens=10)


async def test_suite_usage_keeps_tokens_spent_before_a_scenario_error():
    def boom(trace: Any) -> bool:
        raise RuntimeError("check failed")

    scenario = (
        Scenario("errored")
        .interact("hello")
        .check(_judge(Usage(input_tokens=10, output_tokens=5, total_tokens=15)))
        .check(from_fn(boom))
    )
    suite = Suite(name="errored_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(return_exception=True, verbose=False)

    assert result.errored_count == 1
    assert result.usage == Usage(input_tokens=10, output_tokens=5, total_tokens=15)


async def test_suite_usage_ignores_som_judge_calls():
    judge = LLMJudge(
        prompt="Is the answer correct?",
        judge=SOMJudge(model=UsageReportingSOM(model="example-v1")),
    )
    scenario = Scenario("som").interact("hello").check(judge)
    suite = Suite(name="som_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(verbose=False)

    assert result.passed_count == 1
    assert result.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)


async def test_suite_usage_ignores_embedding_calls():
    check = SemanticSimilarity(
        embedding_model=UsageReportingEmbeddingModel(),
        threshold=0.5,
        reference_text="hello",
        target_key="trace.last.outputs",
    )
    scenario = Scenario("embedded").interact("hello").check(check)
    suite = Suite(name="embedding_suite", target=lambda inputs: inputs)
    suite.append(scenario)

    result = await suite.run(verbose=False)

    assert result.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)


async def test_suite_usage_ignores_llm_calls_made_by_the_target(monkeypatch):
    from giskard.llm import routing

    async def fake_acompletion(*args: Any, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content="hi"),
                    finish_reason="stop",
                    index=0,
                )
            ],
            usage=Usage(input_tokens=99, output_tokens=1, total_tokens=100),
        )

    monkeypatch.setattr(
        routing._default_client, "acompletion", fake_acompletion, raising=False
    )

    async def target(inputs: str) -> str:
        await routing.acompletion(model="openai/gpt-4o-mini", messages=[])
        return inputs

    suite = Suite(name="sut_usage", target=target)
    suite.append(
        Scenario("sut").interact("hello").check(Equals(expected_value="hello"))
    )

    result = await suite.run(verbose=False)

    assert result.passed_count == 1
    assert result.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)


async def test_suite_report_includes_tokens_clause_when_usage_is_nonzero():
    suite = Suite(name="report_suite", target=lambda inputs: inputs)
    suite.append(
        Scenario("judged", tags=["Category:Safety"])
        .interact("hello")
        .check(_judge(Usage(input_tokens=10, output_tokens=5, total_tokens=15)))
    )

    result = await suite.run(verbose=False)

    assert "tokens: in=10 out=5 total=15" in _render(result)
    assert "tokens: in=10 out=5 total=15" in _render(result.group_by("Category"))


async def test_suite_result_usage_round_trips_through_serialization():
    suite = Suite(name="serialization_suite", target=lambda inputs: inputs)
    suite.append(
        Scenario("judged")
        .interact("hello")
        .check(_judge(Usage(input_tokens=10, output_tokens=5, total_tokens=15)))
    )

    result = await suite.run(verbose=False)
    dumped = result.model_dump(mode="json")

    assert dumped["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }

    restored = type(result).model_validate(dumped)
    assert restored.usage == Usage(input_tokens=10, output_tokens=5, total_tokens=15)


def test_suite_result_usage_defaults_to_zero_usage():
    empty = SuiteResult(results=[], duration_ms=0)
    assert empty.usage == Usage(input_tokens=0, output_tokens=0, total_tokens=0)


async def test_junit_export_does_not_gain_token_fields():
    suite = Suite(name="junit_suite", target=lambda inputs: inputs)
    suite.append(
        Scenario("judged")
        .interact("hello")
        .check(_judge(Usage(input_tokens=10, output_tokens=5, total_tokens=15)))
    )

    result = await suite.run(verbose=False)
    xml = result.to_junit_xml()

    root = ET.fromstring(xml)
    assert not any(
        "token" in name.lower() or "usage" in name.lower() for name in root.attrib
    )
    testcase = root.find("testcase")
    assert testcase is not None
    property_names = [
        prop.get("name", "") for prop in testcase.findall("./properties/property")
    ]
    assert not any(
        "token" in name.lower() or "usage" in name.lower() for name in property_names
    )
    assert "tokens: in=" not in xml


@pytest.mark.parametrize("parallel", [False, True])
async def test_suite_usage_is_reported_on_every_run(parallel: bool):
    suite = Suite(name="parallel_flag", target=lambda inputs: inputs)
    suite.append(
        Scenario("judged")
        .interact("hello")
        .check(_judge(Usage(input_tokens=1, output_tokens=2, total_tokens=3)))
    )

    result = await suite.run(parallel=parallel, verbose=False)

    assert result.usage.total_tokens == 3
