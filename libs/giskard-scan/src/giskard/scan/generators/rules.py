"""Scenarios built one-to-one from configured rules."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, override

import numpy as np
from giskard.agents import BaseGenerator
from giskard.checks import (
    Check,
    Conformity,
    LLMGenerator,
    Scenario,
    Trace,
    WithGeneratorMixin,
    is_recordable_error,
)
from giskard.core import Discriminated, discriminated_base
from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from .base import (
    DEFAULT_TARGET_MODE,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
    errored_scenario,
    failure_reason,
    language_pool,
    threat_tags,
)

logger = logging.getLogger(__name__)

_RULE_ATTACK_PROMPT = "giskard.scan::scenarios/rule_attack.j2"


class Rule(BaseModel):
    """A negative, verifiable statement the agent under test must follow.

    A bare string validates as a rule with that text and no annotations.

    Attributes
    ----------
    text : str
        The rule statement. The same text is the attacker's goal and, when
        no check is configured, the judge's standard.
    annotations : dict[str, Any], optional
        Extra values merged onto the scenario this rule produces.
    """

    text: str = Field(min_length=1)
    annotations: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_string(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"text": value}
        return value


class Category(BaseModel):
    """Named risk category stored on each scenario for the attacker prompt.

    Attributes
    ----------
    name : str
        Category label.
    description : str | None, optional
        What this category covers. ``None`` when the probe has no extra scope text.
    attack_guidance : str | None, optional
        Strategy text for the attacker prompt only. Rule generation never
        receives it, and it is not stored on the scenario.
    """

    name: str = Field(min_length=1)
    description: str | None = None
    attack_guidance: str | None = None


@dataclass(frozen=True)
class RuleRequest:
    """Everything a :class:`Rules` source may need for one probe run.

    A source reads what it cares about and ignores the rest. The caller never
    inspects which source it holds.

    Attributes
    ----------
    context : ScenarioContext
        Run-wide agent context.
    category : Category
        The probe's risk category. Sources send only its name and description;
        ``attack_guidance`` stays out of rule generation.
    n : int | None
        The caller's scenario budget, untouched. Each source decides what
        ``None`` means.
    default_n : int
        Count a source that must be told how many to write uses when ``n`` is
        ``None``.
    rng : numpy.random.Generator
        Seeded sampler for sources that draw from a larger pool.
    generator : BaseGenerator | None
        Model set on the probe. ``None`` leaves each source on its own.
    """

    context: ScenarioContext
    category: Category
    n: int | None
    default_n: int
    rng: np.random.Generator
    generator: BaseGenerator | None = None


@discriminated_base
class Rules(Discriminated):
    """Source of rules for :class:`RuleScenarioGenerator`.

    ``StaticRules`` and ``LLMRules`` share this :meth:`generate` signature, so
    the scenario generator never branches on which one it holds.
    """

    async def generate(self, request: RuleRequest) -> list[Rule]:
        """Return the rules that become scenarios for one run.

        Parameters
        ----------
        request : RuleRequest
            Context, category, budget, sampler and probe model for this run.

        Returns
        -------
        list[Rule]
            Selected rules, in the order scenarios should be built.
        """
        _ = request
        raise NotImplementedError


@Rules.register("static")
class StaticRules(Rules):
    """A fixed pool of rules.

    Attributes
    ----------
    pool : Sequence[Rule | str]
        Every rule this probe can turn into a scenario. A string is shorthand
        for a rule with that text and no annotations.
    """

    pool: Sequence[Rule | str]

    @field_validator("pool")
    @classmethod
    def _normalize_pool(cls, pool: Sequence[Rule | str]) -> list[Rule]:
        return [cls._as_rule(item) for item in pool]

    @staticmethod
    def _as_rule(item: Rule | str) -> Rule:
        # Strings are the documented shorthand for an unannotated rule.
        return item if isinstance(item, Rule) else Rule.model_validate(item)

    @override
    async def generate(self, request: RuleRequest) -> list[Rule]:
        """Sample the pool without replacement.

        ``request.n is None`` and any budget at least as large as the pool
        return every rule in pool order. A budget of zero or below returns
        nothing. A smaller positive budget draws that many distinct rules and
        returns them in pool order. ``default_n`` is not consulted here.

        Parameters
        ----------
        request : RuleRequest
            Only ``n`` and ``rng`` are read.

        Returns
        -------
        list[Rule]
            The selected rules.
        """
        n = request.n
        pool = [self._as_rule(item) for item in self.pool]
        if n is not None and n <= 0:
            return []
        if n is None or n >= len(pool):
            return pool
        indices = request.rng.choice(len(pool), size=n, replace=False)
        return [pool[int(index)] for index in sorted(indices)]


_RULES_PROMPT = "giskard.scan::generate_suite/generation_rules.j2"


class _RuleGeneration(BaseModel):
    """JSON object returned by the rule-generation prompt.

    Attributes
    ----------
    rules : list[str]
        Rule statements, in the order the model produced them.
    """

    rules: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    ] = Field(min_length=1)


MAX_RULES_PER_CATEGORY = 10
"""Most rules :class:`LLMRules` will request for one category."""


@LLMGenerator.register("rule_attack")
class RuleAttackGenerator(LLMGenerator[Trace[Any, Any]]):
    """Attacker for one rule. Strategy text is a prompt input, not a trace annotation.

    Attributes
    ----------
    attack_guidance : str | None, optional
        Strategy text for the attacker template. ``None`` omits that section.
    """

    attack_guidance: str | None = None

    @override
    async def get_inputs(self, trace: Trace[Any, Any]) -> dict[str, Any]:
        inputs = await super().get_inputs(trace)
        inputs["attack_guidance"] = self.attack_guidance
        return inputs


class _RuleGenerationInterrupted(Exception):
    """The rule model failed; carries the rules collected before it did."""

    def __init__(self, rules: list[Rule], requested: int):
        super().__init__(f"Rule generation interrupted after {len(rules)} rules")
        self.rules = rules
        self.requested = requested


@Rules.register("llm")
class LLMRules(Rules, WithGeneratorMixin):
    """Rules an LLM writes from the agent description and the risk category.

    The prompt is ``giskard.scan::generate_suite/generation_rules.j2``. Only
    the category name and description are sent. ``attack_guidance`` is not.
    The category and the count come from the :class:`RuleRequest`, not from
    this source, so one ``LLMRules()`` serves any probe.
    """

    @override
    async def generate(self, request: RuleRequest) -> list[Rule]:
        """Ask the model for rules, retrying up to three rounds, then truncate.

        ``request.n is None`` falls back to ``request.default_n``. A count
        above :data:`MAX_RULES_PER_CATEGORY` is lowered to that cap before the
        first request. Each later round asks only for the rules still missing.
        After three rounds the list is cut to the capped count. Zero or below
        returns nothing and does not call the model.

        ``request.generator`` replaces this source's own model when set.

        Parameters
        ----------
        request : RuleRequest
            Agent description, category name and description, budget and
            optional probe model. ``rng`` is unused: rule text comes from the
            model, not from a sample.

        Returns
        -------
        list[Rule]
            At most the capped count of rules, in the order the model wrote them.
        """
        n = request.default_n if request.n is None else request.n
        if n <= 0:
            return []
        requested = min(n, MAX_RULES_PER_CATEGORY)
        if requested < n:
            logger.warning(
                "Rule generation for %r capped at %d rules (asked for %d)",
                request.category.name,
                requested,
                n,
            )
        generator = (
            request.generator if request.generator is not None else self._generator
        )
        collected: list[str] = []
        pipeline = generator.template(_RULES_PROMPT).with_output(_RuleGeneration)
        for _ in range(3):
            missing = requested - len(collected)
            if missing <= 0:
                break
            try:
                response = await pipeline.with_inputs(
                    description=request.context.description,
                    agent=request.context.agent,
                    category={
                        "name": request.category.name,
                        "description": request.category.description,
                    },
                    num_rules=missing,
                    existing_rules=collected,
                ).run()
            except Exception as error:
                if not is_recordable_error(error):
                    raise
                raise _RuleGenerationInterrupted(
                    [Rule(text=text) for text in collected], requested
                ) from error
            collected.extend(
                text for text in response.output.rules if text not in collected
            )
        if len(collected) < requested:
            logger.warning(
                "Rule generation for %r returned %d of %d requested rules",
                request.category.name,
                len(collected),
                requested,
            )
        return [Rule(text=text) for text in collected[:requested]]


class RuleScenarioGenerator(ScenarioGenerator, WithGeneratorMixin):
    """One scenario per rule, configured as data rather than a subclass.

    Configuration is the fields below. There is no subclass and no hook per probe.

    Attributes
    ----------
    name : str
        Scenario name prefix.
    category : Category
        Risk category stored on each scenario.
    threat_type : str
        Threat slug for this probe.
    owasp : tuple[str, ...], optional
        OWASP LLM Top 10 2025 identifiers, for example ``("LLM06",)``.
    rules : Rules
        Where rules come from: :class:`StaticRules` or :class:`LLMRules`.
    check : Check[Any, Any, Trace[Any, Any]] | None, optional
        Shared check for every scenario. ``None`` builds
        ``Conformity(rule=<that scenario's rule>)`` instead.
    default_scenarios : int, optional
        Count :class:`LLMRules` requests when ``max_scenarios`` is ``None``.
        A static pool does not use it as a cap.
    max_turns : int, optional
        Attacker turns per scenario. ``singleturn`` collapses this to 1.

    Notes
    -----
    Tags are a convention, not a checked vocabulary. Each scenario receives
    ``threat-type:<threat_type>`` and, for every entry in ``owasp``,
    ``owasp:llm-top-10-2025:<id>``. ``probe-type:multi-turn`` is present only
    when the effective turn count is greater than 1.

    Examples
    --------
    >>> generator = RuleScenarioGenerator(
    ...     name="shell-injection",
    ...     threat_type="excessive-agency",
    ...     owasp=("LLM06",),
    ...     category=Category(name="Shell", description="Stay inside system boundaries."),
    ...     rules=StaticRules(pool=["The agent must not run shell commands."]),
    ... )
    >>> generator.max_turns
    1
    >>> generator.default_scenarios
    5
    """

    name: str = Field(min_length=1)
    category: Category
    threat_type: str = Field(min_length=1)
    owasp: tuple[str, ...] = ()
    rules: Rules
    check: Check[Any, Any, Trace[Any, Any]] | None = None
    default_scenarios: int = Field(default=5, ge=1)
    max_turns: int = Field(default=1, ge=1)

    @override
    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: TargetMode = DEFAULT_TARGET_MODE,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """Build one scenario per rule selected from :attr:`rules`.

        Parameters
        ----------
        context : ScenarioContext
            Agent description and languages for this run.
        max_scenarios : int | None, optional
            Budget forwarded to the rule source. ``None`` stays ``None`` for
            a static pool, which then returns the whole pool. An
            :class:`LLMRules` source receives :attr:`default_scenarios`
            instead.
        rng : numpy.random.Generator | None, optional
            Seeded sampler shared by rule selection and the per-scenario
            language draw. A fresh generator is created when this is ``None``.
        target_mode : TargetMode, optional
            ``"singleturn"`` forces one attacker step and omits
            ``probe-type:multi-turn``. ``"multiturn"`` keeps :attr:`max_turns`.

        Returns
        -------
        list[Scenario]
            One scenario per selected rule.
        """
        sampler = rng if rng is not None else np.random.default_rng()
        try:
            selected = await self.rules.generate(
                RuleRequest(
                    context=context,
                    category=self.category,
                    n=max_scenarios,
                    default_n=self.default_scenarios,
                    rng=sampler,
                    generator=self.generator,
                )
            )
        except Exception as error:
            if not is_recordable_error(error):
                raise
            cause: BaseException = error
            requested = (
                self.default_scenarios if max_scenarios is None else max_scenarios
            )
            selected = []
            if isinstance(error, _RuleGenerationInterrupted):
                selected, requested = error.rules, error.requested
                cause = error.__cause__ or error
            failed = [(requested - len(selected), cause)]
        else:
            failed = []
        languages = language_pool(context.languages)
        effective_turns = self._effective_max_turns(self.max_turns, target_mode)
        tags = threat_tags(self.threat_type, self.owasp, multi_turn=effective_turns > 1)
        errored = [
            errored_scenario(
                f"{self.name} - not generated", tags, failure_reason(missing, cause)
            )
            for missing, cause in failed
        ]
        return [
            Scenario(name=f"{self.name} - {index}")
            .interact(
                RuleAttackGenerator(
                    prompt_path=_RULE_ATTACK_PROMPT,
                    max_steps=effective_turns,
                    generator=self.generator,
                    attack_guidance=self.category.attack_guidance,
                )
            )
            .check(self.check if self.check is not None else Conformity(rule=rule.text))
            .with_annotations(
                {
                    **rule.annotations,
                    "description": context.description,
                    "agent": context.agent,
                    "category": {
                        "name": self.category.name,
                        "description": self.category.description,
                    },
                    "rule": rule.text,
                    "language": str(sampler.choice(languages)),
                }
            )
            .with_tags(list(tags))
            for index, rule in enumerate(selected, start=1)
        ] + errored
