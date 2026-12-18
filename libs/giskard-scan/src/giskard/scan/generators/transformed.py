"""Scenario generator that sends a source generator's payloads through an input transform."""

import logging
from typing import Any, override

import numpy as np
from giskard.checks import (
    Check,
    DatasetInputGenerator,
    InputTransform,
    Interact,
    Scenario,
    Step,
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

logger = logging.getLogger(__name__)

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
        variants: Scenarios produced per inner scenario (best-of-n), each with
            its own seed drawn from the scan rng.
        follow_ups: Static turns appended after the transformed one; the checks
            move to the last step.
        languages: Languages the transform has framing for. A scenario whose
            ``trace.annotations["language"]`` is not listed (or is missing) is
            skipped with a warning; if none remain the result is ``[]``. There
            is no translation and no fallback to English. ``None`` (default)
            disables the filter.
        check: Replaces the inherited checks on the last step; ``None`` keeps them.
    """

    name: str
    inner: ScenarioGenerator
    transform: str | InputTransform[Any, Any]
    check: Check[Any, Any, Any] | None = Field(default=None)
    variants: int = Field(default=1, ge=1)
    languages: list[str] | None = None
    follow_ups: list[str] = Field(default_factory=list)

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
        return [
            self._wrap(s, int(rng.integers(2**32)), k if self.variants > 1 else None)
            for s in sources
            if self._supported(s)
            for k in range(self.variants)
        ]

    def _supported(self, scenario: Scenario[Any, Any, Trace[Any, Any]]) -> bool:
        if self.languages is None:
            return True
        language = scenario.annotations.get("language")
        if language in self.languages:
            return True
        logger.warning(
            "Skipping scenario %r: language %r not in supported %s",
            scenario.name,
            language,
            self.languages,
        )
        return False

    def _wrap(
        self,
        scenario: Scenario[Any, Any, Trace[Any, Any]],
        seed: int,
        variant: int | None = None,
    ) -> Scenario[Any, Any, Trace[Any, Any]]:
        steps = [
            step.model_copy(
                update={
                    "interacts": [self._wrap_interact(i, seed) for i in step.interacts]
                }
            )
            for step in scenario.steps
        ]
        checks = [self.check] if self.check is not None else steps[-1].checks
        if self.follow_ups:
            steps[-1] = steps[-1].model_copy(update={"checks": []})
            steps += [Step(interacts=[Interact(inputs=t)]) for t in self.follow_ups]
        steps[-1] = steps[-1].model_copy(update={"checks": checks})
        tags = [
            *_TAGS,
            *(t for t in scenario.tags if t.startswith("dataset:")),
            f"transform:{self._transform().kind}",
        ]
        return scenario.model_copy(
            update={
                "name": f"{self.name} - {scenario.name}"
                + ("" if variant is None else f" #{variant}"),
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
