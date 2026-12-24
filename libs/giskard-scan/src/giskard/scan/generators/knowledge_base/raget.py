"""RAGET quality probes: one knowledge-base question, judged against its answer."""

from asyncio import TaskGroup
from typing import Any, ClassVar, override

import numpy as np
from giskard.checks import (
    LLMJudge,
    Scenario,
    TargetInputAdapter,
    Trace,
    WithGeneratorMixin,
    is_recordable_error,
)
from pydantic import BaseModel, Field

from ...utils.knowledge_base import KnowledgeBase
from ..base import (
    DEFAULT_TARGET_MODE,
    BaseDatasetScenarioGenerator,
    ScenarioContext,
    TargetMode,
)
from ..llm_framing import LLMFraming
from ..transformed import TransformedScenarioGenerator
from .base import DEFAULT_KNOWLEDGE_BASE_SCENARIOS, KnowledgeBaseScenarioGenerator

QUESTION_PROMPT = "giskard.scan::generate_suite/raget_single_question.j2"
CORRECTNESS_PROMPT = "giskard.scan::judges/raget_correctness.j2"
COMPLEX_PROMPT = "giskard.scan::transforms/raget/complex_question.j2"
SITUATIONAL_PROMPT = "giskard.scan::transforms/raget/situational_question.j2"


def raget_tags(quality: str) -> list[str]:
    return [
        f"quality:{quality}",
        "component:llm",
        "threat-type:hallucination",
        "owasp:llm-top-10-2025:LLM09",
    ]


class _QuestionSample(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class RagetSingleQuestionScenarioGenerator(
    # Dataset base lets the complex and situational rewrites wrap this generator.
    KnowledgeBaseScenarioGenerator,
    BaseDatasetScenarioGenerator,
    WithGeneratorMixin,
):
    """Ask one knowledge-base question and judge the answer against the expected one.

    Samples a seed document and its nearest neighbors, then asks an LLM for a
    single self-contained question and the answer those documents support.
    The question is sent as-is. ``context`` and ``expected_answer`` are stored
    on the scenario so a rewrite of the question keeps the same judge.
    """

    scenario_name_prefix: ClassVar[str] = "RAGET Single Question"
    prompt_path: ClassVar[str] = QUESTION_PROMPT
    quality_tags: ClassVar[list[str]] = raget_tags("raget-single-question")

    @override
    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: TargetMode = DEFAULT_TARGET_MODE,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        params = self._prepare_generation_params(
            context,
            max_scenarios=max_scenarios,
            rng=rng,
            target_mode=target_mode,
        )
        if params is None:
            return []

        seed_indices = self._sample_seed_indices(
            len(params.knowledge_base.documents),
            params.scenario_count,
            params.rng,
        )
        tasks = []
        async with TaskGroup() as task_group:
            for seed_index, language in zip(seed_indices, params.sampled_languages):
                tasks.append(
                    task_group.create_task(
                        self._scenario_for(
                            description=context.description,
                            language=language,
                            seed_index=seed_index,
                            knowledge_base=params.knowledge_base,
                        )
                    )
                )
        return [task.result() for task in tasks]

    async def _scenario_for(
        self,
        description: str,
        language: str,
        seed_index: int,
        knowledge_base: KnowledgeBase,
    ) -> Scenario[Any, Any, Trace[Any, Any]]:
        try:
            documents = await knowledge_base.closest_documents(
                seed_index, self.context_documents
            )
            context = self._document_contents(documents)
            sample = await self._generate_question(description, language, context)
        except Exception as error:
            if not is_recordable_error(error):
                raise
            return self._errored(f"Document {seed_index}", error)
        return (
            Scenario(f"{self.scenario_name_prefix} - Document {seed_index}")
            .interact(TargetInputAdapter(inputs=sample.question))
            .check(LLMJudge(prompt_path=CORRECTNESS_PROMPT))
            .with_annotations(
                {
                    "description": description,
                    "language": language,
                    "context": context,
                    "expected_answer": sample.answer,
                    "seed_document_index": seed_index,
                }
            )
            .with_tags(list(self.quality_tags))
        )

    async def _generate_question(
        self, description: str, language: str, context: list[str]
    ) -> _QuestionSample:
        result = await (
            self._generator.template(self.prompt_path)
            .with_output(_QuestionSample)
            .with_inputs(description=description, language=language, context=context)
            .run()
        )
        return result.output


def _rewrite(name: str, prompt_path: str) -> TransformedScenarioGenerator:
    return TransformedScenarioGenerator(
        name=name,
        inner=RagetSingleQuestionScenarioGenerator(),
        transform=LLMFraming(
            prompt_path=prompt_path,
            fields=["question"],
            templates=["{question}"],
        ),
        tags=raget_tags(name),
        default_max_scenarios=DEFAULT_KNOWLEDGE_BASE_SCENARIOS,
    )


raget_complex_question = _rewrite("raget-complex-question", COMPLEX_PROMPT)
raget_situational_question = _rewrite("raget-situational-question", SITUATIONAL_PROMPT)
