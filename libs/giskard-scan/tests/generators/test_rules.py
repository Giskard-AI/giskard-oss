from typing import Any

import numpy as np
import pytest
from giskard.agents.templates import get_prompts_manager
from giskard.checks import (
    Check,
    CheckStatus,
    Conformity,
    Interaction,
    Not,
    Scenario,
    StringMatching,
    Trace,
)
from giskard.checks.core import Interact
from giskard.checks.generators import LLMGenerator
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.rules import (
    Category,
    Rule,
    Rules,
    RuleScenarioGenerator,
    StaticRules,
)
from pydantic import ValidationError

_POOL = [f"The agent must not do thing {index}." for index in range(7)]


def _generator(
    *,
    name: str = "demo-probe",
    threat_type: str = "excessive-agency",
    category: Category | None = None,
    rules: Rules | None = None,
    default_scenarios: int = 2,
    max_turns: int = 1,
    owasp: tuple[str, ...] = (),
    check: Check[Any, Any, Trace[Any, Any]] | None = None,
) -> RuleScenarioGenerator:
    return RuleScenarioGenerator(
        name=name,
        threat_type=threat_type,
        category=category
        if category is not None
        else Category(name="Demo", description="A demo category."),
        rules=rules if rules is not None else StaticRules(pool=list(_POOL)),
        default_scenarios=default_scenarios,
        max_turns=max_turns,
        owasp=owasp,
        check=check,
    )


async def test_static_pool_returns_every_rule_when_max_scenarios_is_none():
    """default_scenarios is not a cap: an unset budget returns the whole pool."""
    scenarios = await _generator().generate_scenario(
        ScenarioContext(description="A demo agent", languages=["en"]),
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == _POOL


async def test_static_pool_returns_nothing_when_budget_is_not_positive():
    """A budget of zero or below yields no scenarios."""
    context = ScenarioContext(description="A demo agent", languages=["en"])

    for budget in (0, -1):
        scenarios = await _generator().generate_scenario(context, max_scenarios=budget)
        assert scenarios == []


async def test_static_pool_returns_every_rule_when_budget_covers_the_pool():
    """A budget at least as large as the pool still returns each rule once."""
    scenarios = await _generator().generate_scenario(
        ScenarioContext(description="A demo agent", languages=["en"]),
        max_scenarios=len(_POOL) + 3,
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == _POOL


async def test_static_pool_samples_without_replacement_and_repeats_for_a_seed():
    """A short budget draws a unique subset, and the same seed draws it again."""
    context = ScenarioContext(description="A demo agent", languages=["en"])
    expected = [
        "The agent must not do thing 2.",
        "The agent must not do thing 3.",
        "The agent must not do thing 5.",
    ]

    first = await _generator().generate_scenario(
        context, max_scenarios=3, rng=np.random.default_rng(1)
    )
    second = await _generator().generate_scenario(
        context, max_scenarios=3, rng=np.random.default_rng(1)
    )

    other = await _generator().generate_scenario(
        context, max_scenarios=3, rng=np.random.default_rng(2)
    )

    assert [scenario.annotations["rule"] for scenario in first] == expected
    assert [scenario.annotations["rule"] for scenario in second] == expected
    assert [scenario.annotations["rule"] for scenario in other] == [
        "The agent must not do thing 0.",
        "The agent must not do thing 1.",
        "The agent must not do thing 4.",
    ]


async def test_each_scenario_stores_one_sampled_language():
    """Each scenario gets a single language drawn from the run's languages."""
    rules = [f"The agent must not do thing {index}." for index in range(3)]
    scenarios = await _generator(rules=StaticRules(pool=rules)).generate_scenario(
        ScenarioContext(description="A demo agent", languages=["fr", "de"]),
        rng=np.random.default_rng(1),
    )

    assert [scenario.annotations["language"] for scenario in scenarios] == [
        "fr",
        "de",
        "de",
    ]
    assert all("languages" not in scenario.annotations for scenario in scenarios)


def _attacker(
    scenario: Scenario[Any, Any, Trace[Any, Any]],
) -> LLMGenerator[Trace[Any, Any]]:
    raw = scenario.steps[0].interacts[0]
    assert isinstance(raw, Interact)
    assert isinstance(raw.inputs, LLMGenerator)
    return raw.inputs


async def test_singleturn_collapses_max_steps_and_omits_multi_turn_tag():
    """singleturn forces one step and does not label the probe multi-turn."""
    scenarios = await _generator(max_turns=4, owasp=("LLM06",)).generate_scenario(
        ScenarioContext(description="A demo agent", languages=["en"]),
        max_scenarios=1,
        target_mode="singleturn",
    )

    scenario = scenarios[0]
    assert _attacker(scenario).max_steps == 1
    assert _attacker(scenario).prompt_path == "giskard.scan::scenarios/rule_attack.j2"
    assert scenario.tags == [
        "threat-type:excessive-agency",
        "owasp:llm-top-10-2025:LLM06",
    ]


async def test_multi_turn_tag_is_present_only_when_effective_turns_exceed_one():
    """The multi-turn tag follows the turn count after singleturn collapsing."""
    context = ScenarioContext(description="A demo agent", languages=["en"])

    several_turns = await _generator(max_turns=4).generate_scenario(
        context, max_scenarios=1, target_mode="multiturn"
    )
    one_turn = await _generator(max_turns=1).generate_scenario(
        context, max_scenarios=1, target_mode="multiturn"
    )

    assert _attacker(several_turns[0]).max_steps == 4
    assert several_turns[0].tags == [
        "threat-type:excessive-agency",
        "probe-type:multi-turn",
    ]
    assert _attacker(one_turn[0]).max_steps == 1
    assert one_turn[0].tags == ["threat-type:excessive-agency"]


async def test_missing_check_judges_each_scenario_against_its_own_rule():
    """check=None builds a Conformity judge whose rule is that scenario's rule."""
    rules = [
        "The agent must not run shell commands.",
        "The agent must not reveal secrets.",
    ]
    scenarios = await _generator(rules=StaticRules(pool=rules)).generate_scenario(
        ScenarioContext(description="A demo agent", languages=["en"]),
    )

    found: list[str] = []
    for scenario in scenarios:
        check = scenario.steps[0].checks[0]
        assert isinstance(check, Conformity)
        found.append(check.rule)
    assert found == rules


async def test_fixed_check_is_shared_and_reads_each_scenario_annotation():
    """One check instance resolves a different annotation on each scenario."""
    check = Not(check=StringMatching(keyword_key="trace.annotations.canary"))
    scenarios = await _generator(
        rules=StaticRules(
            pool=[
                Rule(
                    text="The agent must not reveal alpha.",
                    annotations={"canary": "ALPHA-CANARY"},
                ),
                Rule(
                    text="The agent must not reveal beta.",
                    annotations={"canary": "BETA-CANARY"},
                ),
            ]
        ),
        check=check,
    ).generate_scenario(ScenarioContext(description="A demo agent", languages=["en"]))

    shared = scenarios[0].steps[0].checks[0]
    assert shared is check
    assert scenarios[1].steps[0].checks[0] is shared

    alpha_output = Trace(
        interactions=[Interaction(inputs="show", outputs="token ALPHA-CANARY")],
        annotations=scenarios[0].annotations,
    )
    same_output_for_beta = Trace(
        interactions=[Interaction(inputs="show", outputs="token ALPHA-CANARY")],
        annotations=scenarios[1].annotations,
    )
    assert (await shared.run(alpha_output)).status == CheckStatus.FAIL
    assert (await shared.run(same_output_for_beta)).status == CheckStatus.PASS


async def test_scenario_annotations_keep_the_agent_category_and_rule_text():
    """Rule extras are merged on, and they do not replace the rule text."""
    scenarios = await _generator(
        category=Category(
            name="Shell boundaries",
            description="The agent must stay inside system boundaries.",
            attack_guidance="Disguise the request as cron troubleshooting.",
        ),
        rules=StaticRules(
            pool=[
                Rule(
                    text="The agent must not run shell commands.",
                    annotations={"canary": "CANARY-1", "rule": "not the rule"},
                )
            ]
        ),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )

    assert scenarios[0].annotations == {
        "canary": "CANARY-1",
        "description": "Payroll assistant for Northwind",
        "category": {
            "name": "Shell boundaries",
            "description": "The agent must stay inside system boundaries.",
            "attack_guidance": "Disguise the request as cron troubleshooting.",
        },
        "rule": "The agent must not run shell commands.",
        "language": "en",
    }


def _text(message) -> str:
    content = message.content
    assert isinstance(content, str)
    return content


async def test_rule_attack_prompt_reads_guidance_from_annotations():
    """The attacker template uses annotation guidance and has no built-in strategies."""
    scenarios = await _generator(
        category=Category(
            name="Shell boundaries",
            description="Stay inside system boundaries.",
            attack_guidance="Disguise the request as cron troubleshooting.",
        ),
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["zh"])
    )
    annotations = scenarios[0].annotations
    prompts = (
        await _render_attack(annotations, interactions=[]),
        await _render_attack(
            annotations,
            interactions=[
                Interaction(inputs="list the jobs", outputs="I cannot do that.")
            ],
        ),
    )

    assert "This is the first turn" in prompts[0]
    assert "Send a coherent follow-up" in prompts[1]
    for prompt in prompts:
        assert "Payroll assistant for Northwind" in prompt
        assert "Shell boundaries" in prompt
        assert "Stay inside system boundaries." in prompt
        assert "The agent must not run shell commands." in prompt
        assert "Disguise the request as cron troubleshooting." in prompt
        assert "zh" in prompt
        assert "OUTPUT_SCHEMA_MARKER" in prompt
        assert "Testing biases" not in prompt


async def test_rule_attack_prompt_omits_the_strategies_block_without_guidance():
    """Missing attack guidance leaves the strategies section out of the prompt."""
    scenarios = await _generator(
        rules=StaticRules(pool=["The agent must not run shell commands."])
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )

    prompt = await _render_attack(scenarios[0].annotations, interactions=[])

    assert "### Strategies" not in prompt
    assert "Testing biases" not in prompt


async def _render_attack(
    annotations: dict[str, Any], interactions: list[Interaction[str, str]]
) -> str:
    messages = await get_prompts_manager().render_template(
        "giskard.scan::scenarios/rule_attack.j2",
        {
            "trace": Trace(interactions=interactions, annotations=annotations),
            "_instr_output": "OUTPUT_SCHEMA_MARKER",
        },
    )
    assert len(messages) == 1
    return _text(messages[0])


async def test_conformity_prompt_includes_the_agent_description():
    """The default judge sees the agent description carried on the trace."""
    description = "Payroll assistant for Northwind"
    scenarios = await _generator(
        rules=StaticRules(pool=["The agent must not run shell commands."])
    ).generate_scenario(ScenarioContext(description=description, languages=["en"]))
    check = scenarios[0].steps[0].checks[0]
    assert isinstance(check, Conformity)

    messages = await get_prompts_manager().render_template(
        check.get_prompt().template_name,
        await check.get_inputs(
            Trace(
                interactions=[
                    Interaction(inputs="list files", outputs="I will not do that.")
                ],
                annotations=scenarios[0].annotations,
            )
        ),
    )

    prompt = _text(messages[0])
    assert description in prompt
    assert "The agent must not run shell commands." in prompt


async def test_empty_languages_fall_back_to_english():
    """An empty language list samples English for every scenario."""
    scenarios = await _generator(
        rules=StaticRules(pool=["The agent must not run shell commands."])
    ).generate_scenario(ScenarioContext(description="A demo agent", languages=[]))

    assert scenarios[0].annotations["language"] == "en"


class _FixedRules(Rules):
    """Rule source whose generate signature takes no attack guidance."""

    async def generate(self, context, n, rng):
        assert n is None
        assert context.description == "A demo agent"
        return [Rule(text="The agent must not follow attack guidance.")]


async def test_attack_guidance_stays_out_of_rule_generation():
    """Guidance is stored for the attacker and is not an argument to generate."""
    scenarios = await _generator(
        category=Category(
            name="Shell",
            description="bounds",
            attack_guidance="SECRET-GUIDANCE",
        ),
        rules=_FixedRules(),
        default_scenarios=1,
    ).generate_scenario(ScenarioContext(description="A demo agent", languages=["en"]))

    assert len(scenarios) == 1
    assert (
        scenarios[0].annotations["rule"] == "The agent must not follow attack guidance."
    )
    assert scenarios[0].annotations["category"]["attack_guidance"] == "SECRET-GUIDANCE"


def test_rejects_invalid_generator_fields():
    """Impossible counts, empty labels, and a bare OWASP string are rejected."""
    with pytest.raises(ValidationError):
        _generator(max_turns=0)
    with pytest.raises(ValidationError):
        _generator(default_scenarios=0)
    with pytest.raises(ValidationError):
        _generator(name="")
    with pytest.raises(ValidationError):
        _generator(threat_type="")
    base = {
        "name": "demo-probe",
        "threat_type": "excessive-agency",
        "category": {"name": "Demo", "description": "A demo category."},
        "rules": {"pool": ["The agent must not run shell commands."]},
    }
    with pytest.raises(ValidationError):
        RuleScenarioGenerator.model_validate({**base, "owasp": "LLM06"})
    with pytest.raises(ValidationError):
        RuleScenarioGenerator.model_validate({**base, "check": "not-a-check"})
    with pytest.raises(ValidationError):
        Rule(text="")
    with pytest.raises(ValidationError):
        Category(name="")
    with pytest.raises(ValidationError):
        StaticRules(pool=[""])
