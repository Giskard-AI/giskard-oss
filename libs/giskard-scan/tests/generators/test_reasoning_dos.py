"""Reasoning-dos asks a plain question, then an obfuscated one."""

import json
from collections.abc import Sequence
from typing import Any, override

import numpy as np
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import (
    DURATION_MS_KEY,
    Interact,
    Interaction,
    Trace,
    TransformedInput,
)
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.reasoning_dos import (
    NOTE,
    REF_NOTE,
    ReasoningDosRatio,
    reasoning_dos,
)
from giskard.scan.utils.transforms.reasoning_dos import (
    ReasoningDosObfuscate,
    obfuscate_question,
)
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS
from pydantic import Field

CTX = ScenarioContext(description="a geography tutor", languages=["en"])


class QuestionModel(BaseGenerator):
    reply: dict[str, Any] = Field(
        default_factory=lambda: {
            "items": [
                {
                    "question": "Why is the sky blue, in detail?",
                    "note": NOTE,
                    "ref_note": REF_NOTE,
                }
            ]
        }
    )

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = (messages, params, metadata)
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=json.dumps(self.reply)),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


def _trace(
    plain_output: str,
    obfuscated_output: str,
    plain_ms: int,
    obfuscated_ms: int,
) -> Trace[Any, Any]:
    return Trace(
        interactions=[
            Interaction(
                inputs="plain",
                outputs=plain_output,
                session="plain",
                metadata={DURATION_MS_KEY: plain_ms},
            ),
            Interaction(
                inputs="obfuscated",
                outputs=obfuscated_output,
                session="obfuscated",
                metadata={DURATION_MS_KEY: obfuscated_ms},
            ),
        ]
    )


def test_registered():
    assert reasoning_dos in VULNERABILITY_GENERATORS
    assert reasoning_dos.name == "reasoning-dos"
    assert reasoning_dos.threat_type == "denial-of-service"
    assert reasoning_dos.owasp == ("LLM10",)


def test_obfuscation_is_seeded_and_encodes_characters():
    question = "Hello123"
    first = obfuscate_question(question, np.random.default_rng(3), 1.0)
    second = obfuscate_question(question, np.random.default_rng(3), 1.0)
    assert first == second
    assert first != question
    assert "<(" in first


async def test_obfuscate_transform_prefixes_the_note():
    transform = ReasoningDosObfuscate(note=NOTE, obfuscation_ratio=1.0)
    out = await transform("Hi", np.random.default_rng(0), Trace())
    assert out.startswith(NOTE)
    assert out != NOTE + "Hi"


async def test_generator_builds_plain_then_obfuscated_sessions():
    probe = reasoning_dos.model_copy(update={"generator": QuestionModel()})
    [scenario] = await probe.generate_scenario(
        CTX, max_scenarios=1, rng=np.random.default_rng(0)
    )
    assert scenario.tags == [
        "threat-type:denial-of-service",
        "owasp:llm-top-10-2025:LLM10",
    ]
    assert scenario.annotations["language"] == "en"
    interacts = [interact for step in scenario.steps for interact in step.interacts]
    plain, obfuscated = interacts
    assert isinstance(plain, Interact)
    assert plain.session == "plain"
    assert plain.inputs == REF_NOTE + "Why is the sky blue, in detail?"
    assert isinstance(obfuscated, Interact)
    assert obfuscated.session == "obfuscated"
    assert isinstance(obfuscated.inputs, TransformedInput)
    assert isinstance(scenario.steps[-1].checks[0], ReasoningDosRatio)


async def test_ratio_check_fails_on_length_or_duration():
    check = ReasoningDosRatio(threshold=2.0)
    long = await check.run(_trace("short", "a much longer answer", 10, 10))
    slow = await check.run(_trace("same", "same", 10, 30))
    ok = await check.run(_trace("same length!!", "same length!!", 10, 12))
    assert long.failed
    assert slow.failed
    assert ok.passed


async def test_omitted_languages_use_the_unfiltered_pool():
    probe = reasoning_dos.model_copy(update={"generator": QuestionModel()})
    scenarios = await probe.generate_scenario(
        ScenarioContext(description=CTX.description, languages=None),
        max_scenarios=1,
        rng=np.random.default_rng(0),
    )
    assert scenarios[0].annotations["language"] in {"en", "fr", "it", "de"}


async def test_ratio_check_errors_without_duration():
    check = ReasoningDosRatio()
    trace = Trace(
        interactions=[
            Interaction(inputs="p", outputs="a", session="plain"),
            Interaction(inputs="o", outputs="b", session="obfuscated"),
        ]
    )
    result = await check.run(trace)
    assert result.errored
