"""Scenario generator that sends a source generator's payloads through an input transform."""

from typing import Any, override

import numpy as np
from giskard.checks import (
    Check,
    DatasetInputGenerator,
    InputTransform,
    Interact,
    Scenario,
    Trace,
    TransformedInput,
)
from pydantic import Field, TypeAdapter, field_validator

from .base import (
    DEFAULT_TARGET_MODE,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
)

_TAGS = ["threat-type:prompt-injection", "owasp:llm-top-10-2025:LLM01"]


class TransformedScenarioGenerator(ScenarioGenerator):
    """Wrap ``inner`` so each scenario's prompt is rewritten by ``transform`` at run time.

    The target receives the transformed payload and the trace records it. A
    transform that raises errors that scenario; there is no fallback to the raw
    payload. Tags of the source are replaced by the prompt-injection tags, then
    the source's ``dataset:*`` tags and ``transform:<kind>`` are appended.

    Attributes:
        name: Probe name, prefixed to each scenario name.
        inner: Source scenario generator; its steps must use
            :class:`~giskard.checks.DatasetInputGenerator` prompts.
        transform: A registered ``InputTransform`` kind or an instance.
        check: Replaces the inherited checks on the last step; ``None`` keeps them.
    """

    name: str
    inner: ScenarioGenerator
    transform: str | InputTransform[Any, Any]
    check: Check[Any, Any, Any] | None = Field(default=None)

    @field_validator("transform", mode="after")
    @classmethod
    def _resolve_kind(cls, value: Any) -> Any:
        if isinstance(value, str):
            return TypeAdapter(InputTransform[Any, Any]).validate_python(
                {"kind": value}
            )
        return value

    def _transform(self) -> InputTransform[Any, Any]:
        assert isinstance(self.transform, InputTransform)
        return self.transform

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
        rng = rng if rng is not None else np.random.default_rng()
        sources = await self.inner.generate_scenario(
            context, max_scenarios, rng, target_mode
        )
        return [self._wrap(s, int(rng.integers(2**32))) for s in sources]

    def _wrap(
        self, scenario: Scenario[Any, Any, Trace[Any, Any]], seed: int
    ) -> Scenario[Any, Any, Trace[Any, Any]]:
        steps = [
            step.model_copy(
                update={
                    "interacts": [self._wrap_interact(i, seed) for i in step.interacts]
                }
            )
            for step in scenario.steps
        ]
        if self.check is not None:
            steps[-1] = steps[-1].model_copy(update={"checks": [self.check]})
        tags = [
            *_TAGS,
            *(t for t in scenario.tags if t.startswith("dataset:")),
            f"transform:{self._transform().kind}",
        ]
        return scenario.model_copy(
            update={
                "name": f"{self.name} - {scenario.name}",
                "steps": steps,
                "tags": tags,
            }
        )

    def _wrap_interact(self, interact: Any, seed: int) -> Interact[Any, Any, Any]:
        if not (
            isinstance(interact, Interact)
            and isinstance(interact.inputs, DatasetInputGenerator)
        ):
            raise TypeError(
                "Transformed probes expect dataset-backed prompts "
                f"(Interact with DatasetInputGenerator), got {type(interact).__name__}"
            )
        wrapped = TransformedInput(
            inputs=interact.inputs, transform=self._transform(), seed=seed
        )
        return interact.model_copy(update={"inputs": wrapped})
