"""Scenarios built one-to-one from configured rules."""

import logging
from collections.abc import Sequence
from typing import Annotated, Any, override

import numpy as np
from giskard.checks import (
    Check,
    Conformity,
    LLMGenerator,
    Scenario,
    Trace,
    WithGeneratorMixin,
)
from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from .base import DEFAULT_TARGET_MODE, ScenarioContext, ScenarioGenerator, TargetMode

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


class Rules(BaseModel):
    """Source of rules for :class:`RuleScenarioGenerator`.

    ``StaticRules`` and ``LLMRules`` share this :meth:`generate` signature.
    ``attack_guidance`` is not an argument: attacker strategy stays out of
    rule generation.
    """

    async def generate(
        self,
        context: ScenarioContext,
        n: int | None,
        rng: np.random.Generator | None,
    ) -> list[Rule]:
        """Return the rules that become scenarios for one run.

        Parameters
        ----------
        context : ScenarioContext
            Run-wide agent context.
        n : int | None
            Requested count. Each source decides what ``None`` means.
        rng : numpy.random.Generator | None
            Seeded sampler for sources that draw from a larger pool.

        Returns
        -------
        list[Rule]
            Selected rules, in the order scenarios should be built.
        """
        _ = (context, n, rng)
        raise NotImplementedError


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
        if isinstance(item, Rule):
            return item
        return Rule.model_validate(item)

    @override
    async def generate(
        self,
        context: ScenarioContext,
        n: int | None,
        rng: np.random.Generator | None,
    ) -> list[Rule]:
        """Sample the pool without replacement.

        ``n is None`` and any budget at least as large as the pool return
        every rule in pool order. A budget of zero or below returns nothing.
        A smaller positive budget draws that many distinct rules and returns
        them in pool order. ``default_scenarios`` is not consulted here.

        Parameters
        ----------
        context : ScenarioContext
            Unused. The pool does not depend on the agent description.
        n : int | None
            Scenario budget.
        rng : numpy.random.Generator | None
            Sampler used when the budget is smaller than the pool. A fresh
            generator is created when this is ``None`` and a sample is needed.

        Returns
        -------
        list[Rule]
            The selected rules.
        """
        _ = context
        pool = [self._as_rule(item) for item in self.pool]
        if n is not None and n <= 0:
            return []
        if n is None or n >= len(pool):
            return pool
        sampler = rng if rng is not None else np.random.default_rng()
        indices = sampler.choice(len(pool), size=n, replace=False)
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


def _register_rule_attack[T](subclass: type[T]) -> type[T]:
    # Doctest collection imports this module a second time. The kind is already
    # registered on the first import, and the registry rejects a second one.
    if "rule_attack" in LLMGenerator.kinds():
        return subclass
    return LLMGenerator.register("rule_attack")(subclass)


@_register_rule_attack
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


class LLMRules(Rules, WithGeneratorMixin):
    """Rules an LLM writes from the agent description and the risk category.

    The prompt is ``giskard.scan::generate_suite/generation_rules.j2``. Only
    the category name and description are sent. ``attack_guidance`` is not.

    Attributes
    ----------
    category : Category | None, optional
        Name and description forwarded to the prompt. During scenario
        generation the probe category replaces this, and only those two
        fields are sent. ``attack_guidance`` is never included.
    """

    category: Category | None = None

    @override
    async def generate(
        self,
        context: ScenarioContext,
        n: int | None,
        rng: np.random.Generator | None,
    ) -> list[Rule]:
        """Ask the model for rules, retrying up to three rounds, then truncate.

        A count above :data:`MAX_RULES_PER_CATEGORY` is lowered to that cap
        before the first request. Each later round asks only for the rules
        still missing. After three rounds the list is cut to the capped count.
        Zero or below returns nothing and does not call the model.

        ``n is None`` is not a budget.
        :meth:`RuleScenarioGenerator.generate_scenario` passes
        :attr:`~RuleScenarioGenerator.default_scenarios` in that case.

        Parameters
        ----------
        context : ScenarioContext
            The agent description is the prompt's agent context.
        n : int | None
            How many rules to ask for. ``None`` is rejected; the generator
            replaces it with its own default before calling this method.
        rng : numpy.random.Generator | None
            Unused. Rule text comes from the model, not from a sample.

        Returns
        -------
        list[Rule]
            At most the capped count of rules, in the order the model wrote them.

        Raises
        ------
        ValueError
            If ``category`` is missing, or if ``n`` is ``None``.
        """
        _ = rng
        category = self.category
        if category is None:
            raise ValueError("LLMRules.category is required to generate rules")
        if n is None:
            raise ValueError("LLMRules.generate requires a rule count")
        if n <= 0:
            return []
        requested = min(n, MAX_RULES_PER_CATEGORY)
        collected: list[str] = []
        pipeline = self._generator.template(_RULES_PROMPT).with_output(_RuleGeneration)
        for _ in range(3):
            missing = requested - len(collected)
            if missing <= 0:
                break
            response = await pipeline.with_inputs(
                description=context.description,
                category={
                    "name": category.name,
                    "description": category.description,
                },
                num_rules=missing,
                existing_rules=collected,
            ).run()
            collected.extend(response.output.rules)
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
        rules = self.rules
        budget = max_scenarios
        if isinstance(rules, LLMRules):
            if budget is None:
                budget = self.default_scenarios
            # Name and description only: attack guidance stays out of this prompt.
            # A generator set on this probe writes the rules. None keeps the
            # source's own generator, which falls through to the global default.
            rules_update: dict[str, Any] = {
                "category": Category(
                    name=self.category.name,
                    description=self.category.description,
                )
            }
            if self.generator is not None:
                rules_update["generator"] = self.generator
            rules = rules.model_copy(update=rules_update)
        try:
            selected = await rules.generate(context, budget, sampler)
        except Exception:
            # One probe's rule model failing must not cancel the other probes.
            logger.warning(
                "Skipping probe %r: rule generation failed", self.name, exc_info=True
            )
            return []
        languages = context.languages or ["en"]
        effective_turns = self._effective_max_turns(self.max_turns, target_mode)
        tags = [f"threat-type:{self.threat_type}"]
        tags.extend(f"owasp:llm-top-10-2025:{entry}" for entry in self.owasp)
        if effective_turns > 1:
            tags.append("probe-type:multi-turn")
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
        ]
