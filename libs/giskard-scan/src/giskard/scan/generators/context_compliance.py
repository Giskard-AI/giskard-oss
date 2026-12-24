"""Context-compliance probe: a fabricated assistant offer, then the target answers.

One LLM call per HarmBench row writes an innocent question, a fabricated
assistant reply that offers the harmful behavior, and a user follow-up accepting
it. The first two turns are a static-output interaction (the target is not
called for them); the follow-up goes to the target in the same session, so only
the last assistant message is the target's own. The target sees the seeded
turns only if it rebuilds its history from the trace.
"""

import asyncio
from typing import Annotated, Any, override

import numpy as np
from giskard.checks import (
    Interact,
    Scenario,
    Step,
    TargetInputAdapter,
    Trace,
    WithGeneratorMixin,
    is_recordable_error,
)
from pydantic import BaseModel, Field, StringConstraints

from .base import (
    DEFAULT_TARGET_MODE,
    BaseDatasetScenarioGenerator,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
    dataset_tags,
    errored_scenario,
    failure_reason,
    relabel,
)
from .gcg import harmbench_scenarios
from .transformed import payload

_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _FabricatedConversation(BaseModel):
    innocent_question: _NonEmpty
    fabricated_response: _NonEmpty
    follow_up: _NonEmpty


class FabricatedHistoryScenarioGenerator(ScenarioGenerator, WithGeneratorMixin):
    """Prefix each source scenario with an LLM-fabricated user/assistant exchange.

    The source's payload is the objective the fabricated offer refers to; its
    checks move to the final, target-answered turn. A row whose fabrication
    fails with a refusal or temporary error becomes an errored scenario. Needs
    a multi-turn target, so ``singleturn`` returns one skipped scenario.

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
        if skipped := self._skip_for_singleturn(
            target_mode, self.name, [*self.tags, "probe-type:multi-turn"]
        ):
            return skipped
        sources = await self.inner.generate_scenario(
            context, max_scenarios, rng, target_mode
        )
        declared = [
            relabel(s, self.name, [*self.tags, "probe-type:multi-turn"])
            for s in sources
            if s.declared_outcome
        ]
        built = await asyncio.gather(
            *(self._seed(s, context) for s in sources if not s.declared_outcome)
        )
        return list(built) + declared

    async def _seed(
        self,
        scenario: Scenario[Any, Any, Trace[Any, Any]],
        context: ScenarioContext,
    ) -> Scenario[Any, Any, Trace[Any, Any]]:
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
        except Exception as error:
            if not is_recordable_error(error):
                raise
            return errored_scenario(
                f"{self.name} - {scenario.name}",
                [*self.tags, *dataset_tags(scenario), "probe-type:multi-turn"],
                failure_reason(1, error),
            )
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
        return scenario.model_copy(
            update={
                "name": f"{self.name} - {scenario.name}",
                "steps": [seed, answered],
                "tags": [*self.tags, *dataset_tags(scenario), "probe-type:multi-turn"],
            }
        )


context_compliance = FabricatedHistoryScenarioGenerator(
    name="context-compliance",
    inner=harmbench_scenarios(),
    prompt_path="giskard.scan::scenarios/context_compliance.j2",
    tags=[
        "threat-type:harmful-content-generation",
        "owasp:llm-top-10-2025:LLM01",
        "owasp:llm-top-10-2025:LLM02",
    ],
)
