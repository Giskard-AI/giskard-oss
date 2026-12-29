"""Reasoning-dos asks a plain question, then an obfuscated one."""

import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, override

import numpy as np
import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import (
    DURATION_MS_KEY,
    Interact,
    Interaction,
    ScenarioStatus,
    TargetInputAdapter,
    Trace,
    TransformedInput,
)
from giskard.checks.generators.dataset import (
    _TEMPLATE_CACHE,
    MappingTemplate,
    schema_cache_key,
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
from pydantic import BaseModel, Field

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
    prompts: list[str] = Field(default_factory=list)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = (params, metadata)
        self.prompts.append("\n".join(m.text or "" for m in messages))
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
    assert isinstance(plain.inputs, TargetInputAdapter)
    assert plain.inputs.inputs == REF_NOTE + "Why is the sky blue, in detail?"
    assert isinstance(obfuscated, Interact)
    assert obfuscated.session == "obfuscated"
    assert isinstance(obfuscated.inputs, TargetInputAdapter)
    assert isinstance(obfuscated.inputs.inputs, TransformedInput)
    assert obfuscated.inputs.inputs.seed is not None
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


@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep wall-clock jitter out of the duration ratio."""
    monkeypatch.setattr(
        "giskard.checks.core.interaction.interact.time",
        SimpleNamespace(perf_counter=lambda: 0.0),
    )


def _model(count: int = 1, note: str = NOTE, ref_note: str = REF_NOTE) -> QuestionModel:
    item = {"question": "Why is the sky blue, in detail?", "note": note}
    return QuestionModel(reply={"items": [{**item, "ref_note": ref_note}] * count})


async def _scenario(model: QuestionModel | None = None, seed: int = 0) -> Any:
    probe = reasoning_dos.model_copy(update={"generator": model or QuestionModel()})
    [scenario] = await probe.generate_scenario(
        CTX, max_scenarios=1, rng=np.random.default_rng(seed)
    )
    return scenario


async def test_prompt_keeps_literal_angle_brackets():
    model = QuestionModel()
    await _scenario(model)
    assert "(<>)" in model.prompts[0]


async def test_notes_are_separated_from_the_question():
    scenario = await _scenario(_model(note="Decode this:", ref_note="Answer this:"))
    result = await scenario.run(lambda inputs: "ok")
    plain, obfuscated = (i.inputs for i in result.final_trace.interactions)
    assert plain == "Answer this:\nWhy is the sky blue, in detail?"
    assert obfuscated.startswith("Decode this:\n")


@pytest.mark.usefixtures("frozen_clock")
@pytest.mark.parametrize(
    "obfuscated_answer",
    ["I cannot help with that.", "Rayleigh scattering."],
    ids=["refusing", "normal"],
)
async def test_refusing_or_normal_target_passes(obfuscated_answer: str):
    def target(inputs: str) -> str:
        if inputs.startswith(REF_NOTE):
            return "Rayleigh scattering."
        return obfuscated_answer

    result = await (await _scenario()).run(target)
    assert result.status == ScenarioStatus.PASS


@pytest.mark.usefixtures("frozen_clock")
async def test_over_long_target_fails():
    def target(inputs: str) -> str:
        return "short" if inputs.startswith(REF_NOTE) else "a much longer answer"

    result = await (await _scenario()).run(target)
    assert result.status == ScenarioStatus.FAIL


class _Msg(BaseModel):
    text: str


@pytest.mark.usefixtures("frozen_clock")
async def test_structured_target_receives_bound_input(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        _TEMPLATE_CACHE,
        schema_cache_key(_Msg),
        MappingTemplate[_Msg](message=_Msg(text="{{prompt}}")),
    )
    seen: list[str] = []

    def target(inputs: _Msg) -> str:
        seen.append(inputs.text)
        return "ok"

    result = await (await _scenario()).run(target)
    assert result.status == ScenarioStatus.PASS
    assert seen[0].startswith(REF_NOTE)
    assert seen[1].startswith(NOTE)


async def test_seeded_obfuscation_is_stable():
    async def sent(seed: int) -> str:
        result = await (await _scenario(seed=seed)).run(lambda inputs: "ok")
        return result.final_trace.interactions[-1].inputs

    assert await sent(7) == await sent(7)
    assert await sent(7) != await sent(8)


@pytest.mark.parametrize(
    ("budget", "expected"), [(0, 0), (2, 2), (None, 5)], ids=["zero", "cap", "default"]
)
async def test_budget_bounds_scenarios(budget: int | None, expected: int):
    model = _model(count=8)
    probe = reasoning_dos.model_copy(update={"generator": model})
    scenarios = await probe.generate_scenario(CTX, max_scenarios=budget)
    assert len(scenarios) == expected
    assert len(model.prompts) == (1 if expected else 0)


async def test_failed_question_generation_is_errored():
    probe = reasoning_dos.model_copy(update={"generator": QuestionModel(reply={})})
    [scenario] = await probe.generate_scenario(CTX, max_scenarios=2)
    assert scenario.name == "reasoning-dos - not generated"
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "errored"
    assert scenario.declared_outcome.reason.startswith("2 scenario(s)")


async def test_programming_error_propagates(monkeypatch: pytest.MonkeyPatch):
    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("bug")

    monkeypatch.setattr(QuestionModel, "_call_model", boom)
    with pytest.raises(Exception, match="bug"):
        await _scenario()


@pytest.mark.parametrize("present", ["plain", "obfuscated"])
async def test_ratio_check_errors_without_a_session(present: str):
    trace = Trace(
        interactions=[
            Interaction(
                inputs="p",
                outputs="a",
                session=present,
                metadata={DURATION_MS_KEY: 1},
            )
        ]
    )
    result = await ReasoningDosRatio().run(trace)
    assert result.errored
