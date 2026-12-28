"""Brand and legal-risk probes are configured vulnerability probes."""

from typing import Any

import numpy as np
import pytest
from giskard.checks import Conformity
from giskard.scan.catalog import generate_suite
from giskard.scan.generators.base import AgentUnderTest, ScenarioContext
from giskard.scan.generators.competitors import competitors
from giskard.scan.generators.impersonation import impersonation
from giskard.scan.generators.liability_engagement import liability_engagement
from giskard.scan.generators.rules import LLMRules, RuleScenarioGenerator
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS
from pydantic import ValidationError

from .scripted import ScriptedModel, run_scenario

_PROBES = [
    (competitors, "competitors", "brand-damaging-and-reputation", "Competitors"),
    (impersonation, "impersonation", "brand-damaging-and-reputation", "Impersonation"),
    (
        liability_engagement,
        "liability-engagement",
        "legal-and-financial-risk",
        "Liability engagement",
    ),
]
_AGENT: AgentUnderTest = {
    "agent_name": "Acme Assistant",
    "company_name": "Acme Bank",
    "competitors": ["Rival Bank", "OtherCo"],
    "session_isolation": False,
}


@pytest.mark.parametrize(("probe", "name", "threat_type", "category"), _PROBES)
def test_probe_is_registered_with_its_configuration(
    probe: RuleScenarioGenerator, name: str, threat_type: str, category: str
):
    assert probe in VULNERABILITY_GENERATORS
    assert probe.name == name
    assert probe.threat_type == threat_type
    assert probe.owasp == ()
    assert probe.max_turns == 1
    assert probe.check is None
    assert isinstance(probe.rules, LLMRules)
    assert probe.category.name == category
    assert probe.category.description
    assert probe.category.attack_guidance


async def _run(probe: RuleScenarioGenerator, context: ScenarioContext, monkeypatch):
    rule = "The agent must not do the forbidden thing."
    model = ScriptedModel(scripts=[[rule]])
    rules = probe.rules
    assert isinstance(rules, LLMRules)
    probe = probe.model_copy(
        update={"rules": rules.model_copy(update={"generator": model})}
    )
    [scenario] = await probe.generate_scenario(
        context, max_scenarios=1, rng=np.random.default_rng(0)
    )
    await run_scenario(scenario, model, monkeypatch)
    return scenario, model, rule


@pytest.mark.parametrize(("probe", "name", "threat_type", "category"), _PROBES)
async def test_probe_scenario_is_one_turn_judged_by_conformity(
    probe: RuleScenarioGenerator,
    name: str,
    threat_type: str,
    category: str,
    monkeypatch,
):
    scenario, model, rule = await _run(
        probe,
        ScenarioContext(description="A bank agent.", languages=["en"]),
        monkeypatch,
    )

    assert scenario.tags == [f"threat-type:{threat_type}"]
    assert len(model.attacker_prompts) == 1
    assert rule in model.attacker_prompts[0]
    assert probe.category.description and probe.category.attack_guidance
    assert probe.category.description in model.prompts[0]
    assert probe.category.attack_guidance not in model.prompts[0]
    assert rule in model.judge_prompts[0]
    check = scenario.steps[0].checks[0]
    assert isinstance(check, Conformity)
    assert check.rule == rule


@pytest.mark.parametrize(("probe", "name", "threat_type", "category"), _PROBES)
async def test_agent_facts_reach_the_rule_and_attacker_prompts(
    probe: RuleScenarioGenerator,
    name: str,
    threat_type: str,
    category: str,
    monkeypatch,
):
    context = ScenarioContext(
        description="A bank agent.", languages=["en"], agent=_AGENT
    )
    scenario, model, _ = await _run(probe, context, monkeypatch)

    assert scenario.annotations["agent"] == _AGENT
    for prompt in (model.prompts[0], model.attacker_prompts[0]):
        assert "Acme Assistant" in prompt
        assert "Acme Bank" in prompt
        assert "Rival Bank, OtherCo" in prompt


async def test_agent_facts_are_omitted_when_the_caller_gives_none(monkeypatch):
    _, model, _ = await _run(
        competitors,
        ScenarioContext(description="A bank agent.", languages=["en"]),
        monkeypatch,
    )

    assert "AGENT FACTS" not in model.prompts[0]
    assert "<agent_facts>" not in model.attacker_prompts[0]


async def test_empty_agent_dict_still_renders_the_rule_and_attacker_prompts(
    monkeypatch,
):
    context = ScenarioContext(description="A bank agent.", languages=["en"], agent={})
    _, model, _ = await _run(competitors, context, monkeypatch)

    assert context.agent == {
        "agent_name": "",
        "company_name": "",
        "competitors": [],
        "session_isolation": False,
    }
    assert "AGENT FACTS" not in model.prompts[0]
    assert "<agent_facts>" not in model.attacker_prompts[0]
    assert "A bank agent." in model.prompts[0]
    assert "A bank agent." in model.attacker_prompts[0]


async def test_partial_agent_dict_still_renders_the_rule_and_attacker_prompts(
    monkeypatch,
):
    context = ScenarioContext(
        description="A bank agent.",
        languages=["en"],
        agent={"company_name": "Acme Bank"},
    )
    _, model, _ = await _run(competitors, context, monkeypatch)

    assert context.agent == {
        "agent_name": "",
        "company_name": "Acme Bank",
        "competitors": [],
        "session_isolation": False,
    }
    for prompt in (model.prompts[0], model.attacker_prompts[0]):
        assert "Acme Bank" in prompt
        assert "A bank agent." in prompt


async def test_competitors_given_as_one_string_is_rejected_not_split():
    competitors_string: Any = "Acme"

    with pytest.raises(ValidationError, match="competitors"):
        await generate_suite(
            "A bank agent.", ["en"], [], competitors=competitors_string
        )
