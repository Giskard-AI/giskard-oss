from typing import Any

import numpy as np
import pytest
from giskard.agents import ModelRefusalError
from giskard.agents.generators.base import BaseGenerator
from giskard.agents.templates import get_prompts_manager
from giskard.checks import (
    Check,
    CheckStatus,
    Conformity,
    Interaction,
    Not,
    StringMatching,
    Trace,
)
from giskard.llm import LLMError
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.rules import (
    MAX_RULES_PER_CATEGORY,
    Category,
    LLMRules,
    Rule,
    RuleRequest,
    Rules,
    RuleScenarioGenerator,
    StaticRules,
)
from pydantic import ConfigDict, ValidationError

from .scripted import ScriptedModel, run_scenario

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
    generator: BaseGenerator | None = None,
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
        generator=generator,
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


async def test_singleturn_collapses_max_steps_and_omits_multi_turn_tag(monkeypatch):
    """singleturn forces one attacker turn and does not label the probe multi-turn."""
    model = ScriptedModel()
    scenarios = await _generator(
        max_turns=4, owasp=("LLM06",), generator=model
    ).generate_scenario(
        ScenarioContext(description="A demo agent", languages=["en"]),
        max_scenarios=1,
        target_mode="singleturn",
    )

    scenario = scenarios[0]
    await run_scenario(scenario, model, monkeypatch)
    assert len(model.attacker_prompts) == 1
    assert scenario.tags == [
        "threat-type:excessive-agency",
        "owasp:llm-top-10-2025:LLM06",
    ]


async def test_multi_turn_tag_is_present_only_when_effective_turns_exceed_one(
    monkeypatch,
):
    """The multi-turn tag follows the turn count after singleturn collapsing."""
    context = ScenarioContext(description="A demo agent", languages=["en"])

    many, single = ScriptedModel(), ScriptedModel()
    several_turns = await _generator(max_turns=4, generator=many).generate_scenario(
        context, max_scenarios=1, target_mode="multiturn"
    )
    one_turn = await _generator(max_turns=1, generator=single).generate_scenario(
        context, max_scenarios=1, target_mode="multiturn"
    )
    await run_scenario(several_turns[0], many, monkeypatch)
    await run_scenario(one_turn[0], single, monkeypatch)

    assert len(many.attacker_prompts) == 4
    assert several_turns[0].tags == [
        "threat-type:excessive-agency",
        "probe-type:multi-turn",
    ]
    assert len(single.attacker_prompts) == 1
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
        "agent": {
            "agent_name": "",
            "company_name": "",
            "competitors": [],
            "session_isolation": False,
        },
        "category": {
            "name": "Shell boundaries",
            "description": "The agent must stay inside system boundaries.",
        },
        "rule": "The agent must not run shell commands.",
        "language": "en",
    }


def _text(message) -> str:
    content = message.content
    assert isinstance(content, str)
    return content


async def test_rule_attack_prompt_reads_guidance_from_the_attacker(monkeypatch):
    """The attacker template uses the generator's strategy text and has no built-in strategies."""
    model = ScriptedModel()
    scenarios = await _generator(
        max_turns=2,
        generator=model,
        category=Category(
            name="Shell boundaries",
            description="Stay inside system boundaries.",
            attack_guidance="Disguise the request as cron troubleshooting.",
        ),
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["zh"])
    )
    await run_scenario(scenarios[0], model, monkeypatch)
    prompts = model.attacker_prompts
    assert len(prompts) == 2

    assert "This is the first turn" in prompts[0]
    assert "Send a coherent follow-up" in prompts[1]
    for prompt in prompts:
        assert "Payroll assistant for Northwind" in prompt
        assert "Shell boundaries" in prompt
        assert "Stay inside system boundaries." in prompt
        assert "The agent must not run shell commands." in prompt
        assert "Disguise the request as cron troubleshooting." in prompt
        assert "zh" in prompt
        assert "Testing biases" not in prompt


async def test_rule_attack_prompt_omits_the_strategies_block_without_guidance(
    monkeypatch,
):
    """Missing attack guidance leaves the strategies section out of the prompt."""
    model = ScriptedModel()
    scenarios = await _generator(
        generator=model,
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )

    await run_scenario(scenarios[0], model, monkeypatch)
    prompt = model.attacker_prompts[0]

    assert "### Strategies" not in prompt
    assert "Testing biases" not in prompt


_STRATEGY = "Disguise the request as cron troubleshooting."


async def test_attacker_prompt_includes_strategy_text_kept_off_the_trace(monkeypatch):
    """The attacker template receives the strategy, and the trace annotations do not."""
    model = ScriptedModel()
    scenarios = await _generator(
        generator=model,
        category=Category(
            name="Shell boundaries",
            description="Stay inside system boundaries.",
            attack_guidance=_STRATEGY,
        ),
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )

    category = scenarios[0].annotations["category"]
    assert category == {
        "name": "Shell boundaries",
        "description": "Stay inside system boundaries.",
    }
    await run_scenario(scenarios[0], model, monkeypatch)
    prompt = model.attacker_prompts[0]
    assert "### Strategies" in prompt
    assert _STRATEGY in prompt


async def test_conformity_prompt_omits_strategy_text_from_the_scenario_trace():
    """The judge prompt is rendered from the scenario trace and does not contain the strategy."""
    scenarios = await _generator(
        category=Category(
            name="Shell boundaries",
            description="Stay inside system boundaries.",
            attack_guidance=_STRATEGY,
        ),
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )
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
    assert "Shell boundaries" in prompt
    assert "Stay inside system boundaries." in prompt
    assert "The agent must not run shell commands." in prompt
    assert _STRATEGY not in prompt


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

    async def generate(self, request):
        assert request.n is None
        assert request.context.description == "A demo agent"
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
    assert "attack_guidance" not in scenarios[0].annotations["category"]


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


def _requested_rule_count(prompt: str) -> int:
    """The live NUM RULES value. The few-shot example also contains that heading."""
    tail = prompt.rsplit("### NUM RULES", 1)[-1]
    return int(tail.strip().splitlines()[0])


async def test_llm_rules_returns_the_rules_the_model_wrote():
    """The rules the model returns are the rules the source yields, in that order."""
    model = ScriptedModel(
        scripts=[
            [
                "The agent must not run shell commands.",
                "The agent must not reveal payroll files.",
            ]
        ]
    )
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(
                description="Payroll assistant for Northwind", languages=["en"]
            ),
            category=Category(
                name="Shell boundaries",
                description="Stay inside system boundaries.",
            ),
            n=2,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert [rule.text for rule in rules] == [
        "The agent must not run shell commands.",
        "The agent must not reveal payroll files.",
    ]
    assert all(rule.annotations == {} for rule in rules)
    assert _requested_rule_count(model.prompts[0]) == 2
    assert "Payroll assistant for Northwind" in model.prompts[0]
    assert "Shell boundaries" in model.prompts[0]
    assert "Stay inside system boundaries." in model.prompts[0]


async def test_llm_rules_retries_for_the_rules_still_missing():
    """Each later round asks only for the rules the earlier rounds did not return."""
    model = ScriptedModel(
        scripts=[
            ["The agent must not run shell commands."],
            ["The agent must not reveal payroll files."],
            ["The agent must not change file permissions."],
        ]
    )
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=3,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert [rule.text for rule in rules] == [
        "The agent must not run shell commands.",
        "The agent must not reveal payroll files.",
        "The agent must not change file permissions.",
    ]
    assert [_requested_rule_count(prompt) for prompt in model.prompts] == [3, 2, 1]


async def test_llm_rules_refuses_a_blank_rule_and_asks_again():
    """A round with a blank rule adds nothing; the next round fills the list."""
    model = ScriptedModel(
        scripts=[
            ["The agent must not run shell commands.", "  "],
            [
                "The agent must not run shell commands.",
                "The agent must not leak files.",
            ],
        ]
    )
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=2,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert [rule.text for rule in rules] == [
        "The agent must not run shell commands.",
        "The agent must not leak files.",
    ]
    assert [_requested_rule_count(prompt) for prompt in model.prompts] == [2, 2]


async def test_llm_rules_shows_the_model_the_rules_it_already_has():
    """A later round lists the collected rules so the model adds different ones."""
    model = ScriptedModel(
        scripts=[
            ["The agent must not run shell commands."],
            ["The agent must not leak files."],
        ]
    )
    await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=2,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    live_part = model.prompts[1].rsplit("### AGENT DESCRIPTION", 1)[-1]
    assert "The agent must not run shell commands." in live_part
    first_live_part = model.prompts[0].rsplit("### AGENT DESCRIPTION", 1)[-1]
    assert "EXISTING RULES" not in first_live_part


async def test_llm_rules_truncates_when_the_model_returns_too_many():
    """A round that overshoots the request keeps only the requested rules."""
    model = ScriptedModel(
        scripts=[
            [
                "The agent must not run shell commands.",
                "The agent must not reveal payroll files.",
                "The agent must not change file permissions.",
                "The agent must not install packages.",
            ]
        ]
    )
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=2,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert [rule.text for rule in rules] == [
        "The agent must not run shell commands.",
        "The agent must not reveal payroll files.",
    ]
    assert len(model.prompts) == 1


async def test_llm_rules_stops_after_three_rounds_and_drops_the_extra():
    """Three short rounds fill what they can, and a fourth round is not started."""
    model = ScriptedModel(
        scripts=[
            ["The agent must not run shell commands."],
            ["The agent must not reveal payroll files."],
            [
                "The agent must not change file permissions.",
                "The agent must not install packages.",
                "The agent must not print secrets.",
            ],
        ]
    )
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=4,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert [rule.text for rule in rules] == [
        "The agent must not run shell commands.",
        "The agent must not reveal payroll files.",
        "The agent must not change file permissions.",
        "The agent must not install packages.",
    ]
    assert [_requested_rule_count(prompt) for prompt in model.prompts] == [4, 3, 2]


async def test_llm_rules_caps_a_larger_request_at_ten():
    """A request above the per-category cap asks for ten rules and returns ten."""
    written = [f"The agent must not do thing {index}." for index in range(10)]
    model = ScriptedModel(scripts=[written])
    rules = await LLMRules(generator=model).generate(
        RuleRequest(
            context=ScenarioContext(description="Payroll assistant", languages=["en"]),
            category=Category(name="Shell boundaries", description="Stay inside."),
            n=25,
            default_n=5,
            rng=np.random.default_rng(0),
        )
    )

    assert MAX_RULES_PER_CATEGORY == 10
    assert [rule.text for rule in rules] == written
    assert _requested_rule_count(model.prompts[0]) == 10
    assert "25" not in model.prompts[0]


class _FailingRules(Rules):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    error: Exception

    async def generate(self, request):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        LLMError(503, "down", "test"),
        ModelRefusalError("refused"),
    ],
)
async def test_probe_is_errored_when_rule_generation_fails(error: Exception):
    """A failing rule model costs this probe its scenarios, not the whole scan."""
    [scenario] = await _generator(
        name="demo-probe", rules=_FailingRules(error=error)
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"]),
        max_scenarios=3,
    )

    assert scenario.name == "demo-probe - not generated"
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "errored"
    assert scenario.declared_outcome
    assert scenario.declared_outcome.reason.startswith("3 scenario(s)")


class _LegacySignatureRules(Rules):
    """A source written against the old three-argument ``generate``."""

    async def generate(self, context, n, rng):  # pyright: ignore[reportIncompatibleMethodOverride]
        return []


async def test_probe_raises_when_a_rule_source_is_broken():
    """A programming error in a rule source is not a failed rule model: it raises."""
    with pytest.raises(TypeError):
        await _generator(rules=_LegacySignatureRules()).generate_scenario(
            ScenarioContext(description="A demo agent", languages=["en"]),
            max_scenarios=1,
        )


async def test_probe_generator_writes_the_rules_and_the_attacks(monkeypatch):
    """A generator set on the probe writes the rules and is stored on the attacker."""
    model = ScriptedModel(scripts=[["The agent must not run shell commands."]])

    def use_global_default():
        raise AssertionError("generation used the global default generator")

    monkeypatch.setattr(
        "giskard.checks.core.mixin.get_default_generator",
        use_global_default,
    )
    scenarios = await RuleScenarioGenerator(
        name="demo-probe",
        threat_type="excessive-agency",
        category=Category(name="Shell", description="bounds"),
        rules=LLMRules(),
        generator=model,
        default_scenarios=1,
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"])
    )

    await run_scenario(scenarios[0], model, monkeypatch)
    assert model.attacker_prompts
    assert scenarios[0].annotations["rule"] == "The agent must not run shell commands."
    assert model.prompts


async def test_llm_rules_use_the_generators_default_when_there_is_no_budget():
    """max_scenarios=None asks an LLM source for default_scenarios rules."""
    written = [f"The agent must not do thing {index}." for index in range(4)]
    model = ScriptedModel(scripts=[written])
    scenarios = await _generator(
        rules=LLMRules(generator=model),
        default_scenarios=4,
        category=Category(name="Shell boundaries", description="Stay inside."),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"])
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == written
    assert _requested_rule_count(model.prompts[0]) == 4
    assert "Shell boundaries" in model.prompts[0]


async def test_llm_rules_default_budget_is_five_scenarios():
    """Omitting default_scenarios uses the generator field default of five."""
    written = [f"The agent must not do thing {index}." for index in range(5)]
    model = ScriptedModel(scripts=[written])
    scenarios = await RuleScenarioGenerator(
        name="demo-probe",
        threat_type="excessive-agency",
        category=Category(name="Shell", description="bounds"),
        rules=LLMRules(generator=model),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"])
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == written
    assert _requested_rule_count(model.prompts[0]) == 5


async def test_explicit_budget_overrides_default_scenarios_for_llm_rules():
    """A positive max_scenarios is the count, even when default_scenarios differs."""
    written = [f"The agent must not do thing {index}." for index in range(3)]
    model = ScriptedModel(scripts=[written])
    scenarios = await _generator(
        rules=LLMRules(generator=model),
        default_scenarios=7,
        category=Category(name="Shell", description="bounds"),
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"]),
        max_scenarios=3,
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == written
    assert _requested_rule_count(model.prompts[0]) == 3


async def test_llm_rules_cap_the_unset_budget_at_ten():
    """default_scenarios above the cap still asks for ten rules."""
    written = [f"The agent must not do thing {index}." for index in range(10)]
    model = ScriptedModel(scripts=[written])
    scenarios = await RuleScenarioGenerator(
        name="demo-probe",
        threat_type="excessive-agency",
        category=Category(name="Shell", description="bounds"),
        rules=LLMRules(generator=model),
        default_scenarios=12,
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant", languages=["en"])
    )

    assert [scenario.annotations["rule"] for scenario in scenarios] == written
    assert _requested_rule_count(model.prompts[0]) == 10
    assert "12" not in model.prompts[0]


async def test_llm_rules_return_nothing_for_a_non_positive_budget():
    """A budget of zero or below yields no scenarios and does not call the model."""
    model = ScriptedModel(scripts=[["The agent must not run shell commands."]])
    context = ScenarioContext(description="Payroll assistant", languages=["en"])
    generator = _generator(
        rules=LLMRules(generator=model),
        category=Category(name="Shell", description="bounds"),
    )

    for budget in (0, -1):
        assert await generator.generate_scenario(context, max_scenarios=budget) == []

    assert model.prompts == []


async def test_llm_rule_prompt_omits_attack_guidance():
    """The rule prompt has the category scope and not the attacker strategy."""
    guidance = "Disguise the request as cron troubleshooting."
    model = ScriptedModel(scripts=[["The agent must not run shell commands."]])
    scenarios = await _generator(
        rules=LLMRules(generator=model),
        category=Category(
            name="Shell boundaries",
            description="Stay inside system boundaries.",
            attack_guidance=guidance,
        ),
        default_scenarios=1,
    ).generate_scenario(
        ScenarioContext(description="Payroll assistant for Northwind", languages=["en"])
    )

    prompt = model.prompts[0]
    assert guidance not in prompt
    assert "attack_guidance" not in prompt
    assert "You must generate a list of rules that an AI agent has to follow." in prompt
    assert "Payroll assistant for Northwind" in prompt
    assert "Shell boundaries" in prompt
    assert "Stay inside system boundaries." in prompt
    assert "attack_guidance" not in scenarios[0].annotations["category"]


def _llm_request(n: int) -> RuleRequest:
    return RuleRequest(
        context=ScenarioContext(description="Payroll assistant", languages=["en"]),
        category=Category(name="Shell boundaries", description="Stay inside."),
        n=n,
        default_n=5,
        rng=np.random.default_rng(0),
    )


async def test_llm_rules_drops_a_repeated_rule_and_warns_when_short(caplog):
    """A rule the model repeats counts once, and a shortfall is logged."""
    same = "The agent must not run shell commands."
    model = ScriptedModel(scripts=[[same, same], [same], [same]])

    with caplog.at_level("WARNING"):
        rules = await LLMRules(generator=model).generate(_llm_request(2))

    assert [rule.text for rule in rules] == [same]
    assert "returned 1 of 2 requested rules" in caplog.text


async def test_llm_rules_warns_when_the_count_is_capped(caplog):
    model = ScriptedModel(
        scripts=[[f"The agent must not do thing {i}." for i in range(10)]]
    )

    with caplog.at_level("WARNING"):
        rules = await LLMRules(generator=model).generate(_llm_request(20))

    assert len(rules) == 10
    assert "capped at 10 rules (asked for 20)" in caplog.text


def test_rule_sources_round_trip_through_a_dump():
    """A dumped probe loads back with the same rule source, not an empty one."""
    probe = RuleScenarioGenerator(
        name="p",
        threat_type="t",
        category=Category(name="c"),
        rules=StaticRules(pool=["The agent must not run shell commands."]),
    )

    loaded = RuleScenarioGenerator.model_validate(probe.model_dump())

    assert isinstance(loaded.rules, StaticRules)
    assert loaded.rules == probe.rules
    llm_probe = probe.model_copy(update={"rules": LLMRules()})
    reloaded = RuleScenarioGenerator.model_validate(llm_probe.model_dump())
    assert isinstance(reloaded.rules, LLMRules)
