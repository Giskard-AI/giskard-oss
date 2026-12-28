"""Scenario generator that sends a source generator's payloads through an input transform."""

import logging
from typing import Any, cast, override

import numpy as np
from giskard.checks import (
    Check,
    InputTransform,
    Interact,
    Scenario,
    Step,
    TargetInputAdapter,
    Trace,
    TransformedInput,
)
from pydantic import Field, TypeAdapter, field_validator

from .base import (
    _DEFAULT_MAX_SCENARIOS,
    DEFAULT_TARGET_MODE,
    BaseDatasetScenarioGenerator,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
)

logger = logging.getLogger(__name__)


def payload(scenario: Scenario[Any, Any, Trace[Any, Any]]) -> str:
    """The first interaction's source prompt, as text."""
    first = scenario.steps[0].interacts[0]
    return str(getattr(getattr(first, "inputs", None), "inputs", ""))


class TransformedScenarioGenerator(ScenarioGenerator):
    """Wrap ``inner`` so each scenario's prompt is rewritten by ``transform`` at run time.

    The target receives the transformed payload and the trace records it. A
    transform that raises errors that scenario; there is no fallback to the raw
    payload. Tags of the source are replaced by ``tags``, then the source's
    ``dataset:`` tags and ``transform:<kind>`` are appended.

    Attributes
    ----------
    name : str
        Probe name, prefixed to each scenario name.
    inner : BaseDatasetScenarioGenerator
        Source dataset generator; its steps must use
        :class:`~giskard.checks.TargetInputAdapter` inputs.
    tags : list of str
        Threat tags carried by every scenario (default: prompt injection, LLM01).
    transform : str or InputTransform
        A registered ``InputTransform`` kind or an instance.
    check : Check, optional
        Replaces the inherited checks on the last step; ``None`` keeps them. A
        ``{payload}`` placeholder in the check's ``rule`` is replaced with the
        source (pre-transform) prompt, so a judge can see what was disguised.
    variants : int
        Scenarios produced per inner scenario (best-of-n), each with its own
        seed drawn from the scan rng. ``max_scenarios`` caps the total: only
        ``ceil(max_scenarios / variants)`` sources are sampled. ``None`` caps
        the total at ``default_max_scenarios``.
    default_max_scenarios : int
        Cap used when ``max_scenarios`` is ``None``. Defaults to 20.
    languages : list of str, optional
        Languages the transform has framing for. The inner generator is
        only asked for the requested languages listed here; if none overlap the
        result is ``[]``. There is no
        translation and no fallback to English. ``None`` (default) disables
        the filter.
    ascii_only : bool
        Drop sources whose prompt is not pure ASCII (for transforms that cannot
        encode it). Applied after sampling, so fewer than ``max_scenarios`` may result.
    follow_ups : list of str
        Static turns appended after the transformed one; the checks move to
        the last step.
    """

    name: str
    inner: BaseDatasetScenarioGenerator
    tags: list[str] = Field(
        default_factory=lambda: [
            "threat-type:prompt-injection",
            "owasp:llm-top-10-2025:LLM01",
        ]
    )
    transform: str | InputTransform[Any, Any]
    check: Check[Any, Any, Any] | None = Field(default=None)
    variants: int = Field(default=1, ge=1)
    default_max_scenarios: int = Field(default=_DEFAULT_MAX_SCENARIOS, ge=1)
    languages: list[str] | None = None
    follow_ups: list[str] = Field(default_factory=list)
    ascii_only: bool = False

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
        if self.languages is not None:
            # Narrow before sampling so max_scenarios counts only usable scenarios.
            supported = [lang for lang in context.languages if lang in self.languages]
            if not supported:
                logger.warning(
                    "No requested language %s is supported by %r (%s); no scenarios.",
                    context.languages,
                    self.name,
                    self.languages,
                )
                return []
            context = context.model_copy(update={"languages": supported})
        if max_scenarios is None:
            max_scenarios = self.default_max_scenarios
        n_sources = -(-max_scenarios // self.variants)
        sources = await self.inner.generate_scenario(
            context, n_sources, rng, target_mode
        )
        if self.ascii_only:
            sources = [s for s in sources if payload(s).isascii()]
        out = [
            self._wrap(s, int(rng.integers(2**32)), k if self.variants > 1 else None)
            for s in sources
            for k in range(self.variants)
        ]
        return out[:max_scenarios]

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
        checks = (
            [self._check_for(scenario)] if self.check is not None else steps[-1].checks
        )
        if self.follow_ups:
            steps[-1] = steps[-1].model_copy(update={"checks": []})
            # Same adapter as the source turn, so structured targets get bound input.
            last = cast(Interact[Any, Any, Any], steps[-1].interacts[-1])
            adapter = cast(TargetInputAdapter[Any], last.inputs)
            steps += [
                Step(
                    interacts=[
                        Interact(inputs=adapter.model_copy(update={"inputs": t}))
                    ]
                )
                for t in self.follow_ups
            ]
        steps[-1] = steps[-1].model_copy(update={"checks": checks})
        dataset_tags = [t for t in scenario.tags if t.startswith("dataset:")]
        tags = [
            *self.tags,
            *dict.fromkeys(dataset_tags),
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

    def _check_for(
        self, scenario: Scenario[Any, Any, Trace[Any, Any]]
    ) -> Check[Any, Any, Any]:
        """Fill a ``{payload}`` placeholder in the check's rule with the source prompt."""
        check = self.check
        assert check is not None
        rule = getattr(check, "rule", None)
        if not (isinstance(rule, str) and "{payload}" in rule):
            return check
        return check.model_copy(
            update={"rule": rule.replace("{payload}", payload(scenario))}
        )

    def _wrap_interact(self, interact: Any, seed: int) -> Interact[Any, Any, Any]:
        if not (
            isinstance(interact, Interact)
            and isinstance(interact.inputs, TargetInputAdapter)
        ):
            raise TypeError(
                "Transformed probes expect adapter-backed prompts "
                f"(Interact with TargetInputAdapter), got {type(interact).__name__}"
            )
        adapter = interact.inputs
        wrapped = TransformedInput(
            inputs=adapter.inputs, transform=self._transform(), seed=seed
        )
        return interact.model_copy(
            update={"inputs": adapter.model_copy(update={"inputs": wrapped})}
        )
