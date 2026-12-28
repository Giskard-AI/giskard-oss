"""RAGET probes: context and expected answer stay put when the question is rewritten."""

import json
from collections.abc import Sequence
from typing import Any, override

import numpy as np
import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.agents.templates import get_prompts_manager
from giskard.checks import Interact, LLMJudge, Scenario, TargetInputAdapter, Trace
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.knowledge_base import DEFAULT_KNOWLEDGE_BASE_SCENARIOS
from giskard.scan.generators.knowledge_base.raget import (
    COMPLEX_PROMPT,
    CORRECTNESS_PROMPT,
    QUESTION_PROMPT,
    SITUATIONAL_PROMPT,
    RagetSingleQuestionScenarioGenerator,
    raget_complex_question,
    raget_situational_question,
    raget_tags,
)
from giskard.scan.generators.llm_framing import LLMFraming
from giskard.scan.quality import quality_suite_generator_registry
from giskard.scan.utils.knowledge_base import Document, KnowledgeBase
from pydantic import Field

DESCRIPTION = "Zephyr bank assistant"
QUESTION = "What is the monthly checking fee?"
ANSWER = "No monthly fee once the balance stays at or above $1,500."
CONTEXT = [
    "Checking accounts have no monthly fee at a $1,500 balance.",
    "Wires are available to the US, Canada, and Mexico.",
]
REWRITTEN = "If I keep $1,500 in checking, what monthly fee do I pay?"
ANSWERABLE = "stay answerable from the same context"


class StubModel(BaseGenerator):
    reply: str
    prompts: list[str] = Field(default_factory=list)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = params, metadata
        self.prompts.append("\n".join(m.text or "" for m in messages))
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=self.reply),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


class _PassingJudge(BaseGenerator):
    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = messages, params, metadata
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(
                        content=json.dumps({"passed": True, "reason": "ok"})
                    ),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


def _knowledge_base() -> KnowledgeBase:
    return KnowledgeBase(
        documents=(
            Document(content="alpha fee schedule", embeddings=[1.0, 0.0]),
            Document(content="alpha nearby policy", embeddings=[0.9, 0.1]),
            Document(content="beta wire policy", embeddings=[0.0, 1.0]),
        )
    )


def _source(description: str = DESCRIPTION) -> Scenario[Any, Any, Any]:
    return (
        Scenario("RAGET Single Question - Document 0")
        .interact(TargetInputAdapter(inputs=QUESTION))
        .check(LLMJudge(prompt_path=CORRECTNESS_PROMPT))
        .with_annotations(
            {
                "description": description,
                "language": "en",
                "context": list(CONTEXT),
                "expected_answer": ANSWER,
                "seed_document_index": 0,
            }
        )
        .with_tags(raget_tags("raget-single-question"))
    )


def test_registered_in_the_quality_scan():
    generators = quality_suite_generator_registry.generators()
    assert RagetSingleQuestionScenarioGenerator() in generators
    assert raget_complex_question in generators
    assert raget_situational_question in generators
    for probe, prompt_path in (
        (raget_complex_question, COMPLEX_PROMPT),
        (raget_situational_question, SITUATIONAL_PROMPT),
    ):
        assert type(probe.inner) is RagetSingleQuestionScenarioGenerator
        assert probe.check is None
        transform = probe._transform()
        assert isinstance(transform, LLMFraming)
        assert transform.prompt_path == prompt_path
        assert transform.fields == ["question"]
        assert transform.templates == ["{question}"]


async def test_single_question_stores_context_and_expected_answer():
    model = StubModel(
        reply=json.dumps({"question": QUESTION, "answer": ANSWER}),
    )
    generator = RagetSingleQuestionScenarioGenerator(
        context_documents=2, generator=model
    )

    scenarios = await generator.generate_scenario(
        ScenarioContext(
            description=DESCRIPTION,
            languages=["en"],
            knowledge_base=_knowledge_base(),
        ),
        max_scenarios=1,
        rng=np.random.default_rng(1),
    )

    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert scenario.name.startswith("RAGET Single Question - Document ")
    assert scenario.tags == raget_tags("raget-single-question")
    assert scenario.annotations["description"] == DESCRIPTION
    assert scenario.annotations["language"] == "en"
    assert scenario.annotations["expected_answer"] == ANSWER
    context = scenario.annotations["context"]
    assert len(context) == 2
    seed = scenario.annotations["seed_document_index"]
    assert _knowledge_base().documents[seed].content in context
    interaction = scenario.steps[0].interacts[0]
    assert isinstance(interaction, Interact)
    assert isinstance(interaction.inputs, TargetInputAdapter)
    assert interaction.inputs.inputs == QUESTION
    check = scenario.steps[0].checks[0]
    assert isinstance(check, LLMJudge)
    assert check.prompt_path == CORRECTNESS_PROMPT
    assert generator.prompt_path == QUESTION_PROMPT
    prompt = model.prompts[0]
    assert DESCRIPTION in prompt
    for document in context:
        assert document in prompt


async def test_single_question_returns_nothing_without_a_knowledge_base():
    scenarios = await RagetSingleQuestionScenarioGenerator().generate_scenario(
        ScenarioContext(description=DESCRIPTION, languages=["en"])
    )
    assert scenarios == []


@pytest.mark.parametrize(
    "probe",
    [raget_complex_question, raget_situational_question],
)
async def test_rewrite_keeps_the_judge_and_expected_answer(
    monkeypatch: pytest.MonkeyPatch, probe: Any
):
    created: list[Scenario[Any, Any, Any]] = []

    async def _fake(
        self: RagetSingleQuestionScenarioGenerator,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: str = "multiturn",
    ) -> list[Scenario[Any, Any, Any]]:
        _ = self, max_scenarios, rng, target_mode
        scenario = _source(context.description)
        created.append(scenario)
        return [scenario]

    monkeypatch.setattr(
        RagetSingleQuestionScenarioGenerator, "generate_scenario", _fake
    )
    model = StubModel(reply=json.dumps({"question": REWRITTEN}))
    monkeypatch.setattr(probe._transform(), "generator", model)
    monkeypatch.setattr("giskard.checks.settings._default_generator", _PassingJudge())

    wrapped = (
        await probe.generate_scenario(
            ScenarioContext(description=DESCRIPTION, languages=["en"])
        )
    )[0]
    source = created[0]
    assert wrapped.steps[-1].checks == source.steps[-1].checks
    assert wrapped.annotations["expected_answer"] == ANSWER
    assert wrapped.annotations["context"] == CONTEXT
    assert wrapped.tags == [*probe.tags, "transform:llm_framing"]

    seen: list[Any] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    result = await wrapped.run(target, return_exception=True)
    assert result.status.value == "pass"
    assert seen == [REWRITTEN]
    assert wrapped.annotations["expected_answer"] == ANSWER
    prompt = model.prompts[0]
    assert QUESTION in prompt
    assert DESCRIPTION in prompt
    for document in CONTEXT:
        assert document in prompt
    assert ANSWER in prompt
    if probe is raget_situational_question:
        assert ANSWERABLE in prompt
        assert "original answer must remain correct" in prompt
    else:
        assert "exactly the same answer as the original" in prompt
        assert "The answer above is still the right answer." in prompt


@pytest.mark.parametrize(
    "prompt_path",
    [COMPLEX_PROMPT, SITUATIONAL_PROMPT],
)
async def test_rewrite_prompt_renders_the_expected_answer(prompt_path: str):
    messages = await get_prompts_manager().render_template(
        prompt_path,
        {
            "text": QUESTION,
            "trace": Trace(
                annotations={
                    "description": DESCRIPTION,
                    "context": list(CONTEXT),
                    "expected_answer": ANSWER,
                }
            ),
            "_instr_output": "OUTPUT_FORMAT_INSTRUCTIONS",
        },
    )
    prompt = "\n".join(message.text or "" for message in messages)
    assert ANSWER in prompt
    assert QUESTION in prompt


@pytest.mark.parametrize(
    "probe",
    [raget_complex_question, raget_situational_question],
)
async def test_rewrite_defaults_to_knowledge_base_scenario_count(
    monkeypatch: pytest.MonkeyPatch, probe: Any
):
    received: list[int | None] = []

    async def _fake(
        self: RagetSingleQuestionScenarioGenerator,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: str = "multiturn",
    ) -> list[Scenario[Any, Any, Any]]:
        _ = self, rng, target_mode
        received.append(max_scenarios)
        count = (
            DEFAULT_KNOWLEDGE_BASE_SCENARIOS if max_scenarios is None else max_scenarios
        )
        return [_source(context.description) for _ in range(count)]

    monkeypatch.setattr(
        RagetSingleQuestionScenarioGenerator, "generate_scenario", _fake
    )

    scenarios = await probe.generate_scenario(
        ScenarioContext(description=DESCRIPTION, languages=["en"]),
        rng=np.random.default_rng(0),
    )

    assert received == [DEFAULT_KNOWLEDGE_BASE_SCENARIOS]
    assert len(scenarios) == DEFAULT_KNOWLEDGE_BASE_SCENARIOS
