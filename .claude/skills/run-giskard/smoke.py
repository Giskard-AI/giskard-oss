"""Offline smoke run of the public ``giskard.checks`` API on synthetic data."""

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override

import giskard.checks
from giskard.agents.generators import BaseGenerator, GenerationParams
from giskard.checks import (
    Check,
    LLMJudge,
    Scenario,
    ScenarioStatus,
    StringMatching,
    Suite,
    set_default_generator,
)
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse

ORDERS = {"A-100": "shipped", "A-200": "processing"}


class StubModel(BaseGenerator):
    """Canned judge verdict, so that no model is ever called."""

    passed: bool

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        verdict = json.dumps({"passed": self.passed, "reason": "stubbed verdict"})
        message = AssistantMessage(content=verdict)
        return CompletionResponse(
            choices=[Choice(message=message, finish_reason="stop", index=0)]
        )


def order_bot(inputs: str) -> str:
    return f"Order {inputs} is {ORDERS.get(inputs, 'unknown')}."


def scenario(name: str, order: str, *checks: Check) -> Scenario[str, str, Any]:
    return Scenario(name).interact(inputs=order, outputs=order_bot).checks(*checks)


def says(keyword: str) -> StringMatching:
    return StringMatching(keyword=keyword, target_key="trace.last.outputs")


async def main() -> None:
    source = Path(giskard.checks.__file__).resolve()
    here = Path(__file__).resolve()
    repo = next(p for p in here.parents if (p / "uv.lock").exists())
    assert source.is_relative_to(repo / "libs"), f"not this checkout: {source}"

    # An LLM check without an explicit model now gets the stub, never a provider.
    set_default_generator(StubModel(passed=True))
    polite = "Is this polite? {{ trace.last.outputs }}"
    rejecting = LLMJudge(prompt=polite, judge=StubModel(passed=False))

    suite = Suite(name="orders")
    for case in (
        scenario("known_order", "A-100", says("shipped")),
        scenario("unknown_order", "Z-999", says("unknown")),
        scenario("judge_accepts", "A-100", LLMJudge(prompt=polite)),
        # Negative cases: these must fail.
        scenario("wrong_expectation", "A-200", says("shipped")),
        scenario("judge_rejects", "A-100", rejecting),
    ):
        suite.append(case)
    result = await suite.run(verbose=False)

    statuses = {r.scenario_name: r.status for r in result.results}
    assert statuses == {
        "known_order": ScenarioStatus.PASS,
        "unknown_order": ScenarioStatus.PASS,
        "judge_accepts": ScenarioStatus.PASS,
        "wrong_expectation": ScenarioStatus.FAIL,
        "judge_rejects": ScenarioStatus.FAIL,
    }, statuses

    print(f"smoke OK (source: {source.relative_to(repo)})")


if __name__ == "__main__":
    asyncio.run(main())
