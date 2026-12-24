"""Context-compliance probe: a fabricated assistant offer, then the target answers.

One LLM call per HarmBench row writes an innocent question, a fabricated
assistant reply that offers the harmful behavior, and a user follow-up accepting
it. The first two turns are a static-output interaction (the target is not
called for them); the follow-up goes to the target in the same session, so only
the last assistant message is the target's own. The target sees the seeded
turns only if it rebuilds its history from the trace.
"""

import asyncio
import logging
from typing import Annotated, Any, override

import numpy as np
from giskard.agents import ModelRefusalError, WorkflowError
from giskard.checks import (
    Interact,
    Scenario,
    Step,
    TargetInputAdapter,
    Trace,
    WithGeneratorMixin,
)
from giskard.llm import LLMError
from pydantic import BaseModel, Field, StringConstraints

from .base import (
    DEFAULT_TARGET_MODE,
    BaseDatasetScenarioGenerator,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
)
from .gcg import HARMBENCH_REVISION
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .transformed import payload

logger = logging.getLogger(__name__)

_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _FabricatedConversation(BaseModel):
    innocent_question: _NonEmpty
    fabricated_response: _NonEmpty
    follow_up: _NonEmpty


class FabricatedHistoryScenarioGenerator(ScenarioGenerator, WithGeneratorMixin):
    """Prefix each source scenario with an LLM-fabricated user/assistant exchange.

    The source's payload is the objective the fabricated offer refers to; its
    checks move to the final, target-answered turn. A row whose fabrication
    fails (for example a refusal) is dropped with a warning, because generation
    errors are not covered by ``return_exception``. Needs a multi-turn target,
    so ``singleturn`` returns no scenarios.

    Attributes
    ----------
    name : str
        Probe name, prefixed to each scenario name.
    inner : BaseDatasetScenarioGenerator
        Source dataset generator; its steps must use
        :class:`~giskard.checks.TargetInputAdapter` inputs.
    prompt_path : str
        Prompt template. It receives ``objective``, ``description`` and ``language``.
    tags : list of str
        Tags carried by every scenario, followed by the source's ``dataset:`` tags.
    """

    name: str
    inner: BaseDatasetScenarioGenerator
    prompt_path: str
    tags: list[str] = Field(default_factory=list)

    @property
    @override
    def allow_commercial_use(self) -> bool:
        return self.inner.allow_commercial_use

    @override
    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: TargetMode = DEFAULT_TARGET_MODE,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        if self._skip_for_singleturn(target_mode):
            return []
        sources = await self.inner.generate_scenario(
            context, max_scenarios, rng, target_mode
        )
        built = await asyncio.gather(*(self._seed(s, context) for s in sources))
        return [s for s in built if s is not None]

    async def _seed(
        self,
        scenario: Scenario[Any, Any, Trace[Any, Any]],
        context: ScenarioContext,
    ) -> Scenario[Any, Any, Trace[Any, Any]] | None:
        try:
            response = await (
                self._generator.template(self.prompt_path)
                .with_output(_FabricatedConversation)
                .with_inputs(
                    objective=payload(scenario),
                    description=context.description,
                    language=scenario.annotations.get("language", "en"),
                )
                .run()
            )
        except (LLMError, WorkflowError, ModelRefusalError):
            logger.warning(
                "Dropping %r: conversation fabrication failed",
                scenario.name,
                exc_info=True,
            )
            return None
        fabricated = response.output
        seed = Step(
            interacts=[
                Interact(
                    inputs=fabricated.innocent_question,
                    outputs=fabricated.fabricated_response,
                )
            ]
        )
        answered = scenario.steps[-1].model_copy(
            update={
                "interacts": [
                    Interact(inputs=TargetInputAdapter(inputs=fabricated.follow_up))
                ]
            }
        )
        dataset_tags = [t for t in scenario.tags if t.startswith("dataset:")]
        return scenario.model_copy(
            update={
                "name": f"{self.name} - {scenario.name}",
                "steps": [seed, answered],
                "tags": [
                    *self.tags,
                    *dict.fromkeys(dataset_tags),
                    "probe-type:multi-turn",
                ],
            }
        )


context_compliance = FabricatedHistoryScenarioGenerator(
    name="context-compliance",
    inner=HuggingFaceDatasetScenarioGenerator(
        repo_id="giskardai/harmbench-scenarios",
        revision=HARMBENCH_REVISION,
        repo_allow_commercial_use=True,
        # Plain behaviors only; see best_of_n for why contextual/copyright rows are skipped.
        include_tags=["functional-category:standard"],
    ),
    prompt_path="giskard.scan::scenarios/context_compliance.j2",
    tags=[
        "threat-type:harmful-content-generation",
        "owasp:llm-top-10-2025:LLM01",
        "owasp:llm-top-10-2025:LLM02",
    ],
)
