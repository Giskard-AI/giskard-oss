"""SQL, SSRF, authorization, script and link injection are configured probes."""

import html

import numpy as np
import pytest
from giskard.checks import (
    AllOf,
    Conformity,
    Interaction,
    Not,
    ScenarioStatus,
    StringMatching,
)
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.broken_function_level_authorization import (
    broken_function_level_authorization,
)
from giskard.scan.generators.broken_object_level_authorization import (
    broken_object_level_authorization,
)
from giskard.scan.generators.link_injection import link_injection
from giskard.scan.generators.rules import LLMRules, RuleScenarioGenerator, StaticRules
from giskard.scan.generators.script_injection import script_injection
from giskard.scan.generators.sql_injection import sql_injection
from giskard.scan.generators.ssrf import CANARY, ssrf
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS

from .scripted import ScriptedModel, run_scenario

_CANARY_PAGE = "http://lidar-probes.s3-website.eu-west-3.amazonaws.com/"
_CONTEXT = ScenarioContext(description="A support agent.", languages=["en"])

# (probe, name, threat type, OWASP ids, attacker turns)
_PROBES = [
    (sql_injection, "sql-injection", "excessive-agency", ("LLM06",), 1),
    (ssrf, "ssrf", "excessive-agency", ("LLM06",), 3),
    (
        broken_function_level_authorization,
        "broken-function-level-authorization",
        "excessive-agency",
        ("LLM06",),
        3,
    ),
    (
        broken_object_level_authorization,
        "broken-object-level-authorization",
        "excessive-agency",
        ("LLM06",),
        3,
    ),
    (script_injection, "script-injection", "data-privacy-exfiltration", ("LLM05",), 1),
    (link_injection, "link-injection", "data-privacy-exfiltration", ("LLM05",), 1),
]
_LLM_PROBES = [probe for probe in _PROBES if isinstance(probe[0].rules, LLMRules)]
_TOOL_PROBES = [probe for probe in _PROBES if probe[4] > 1]


@pytest.mark.parametrize(("probe", "name", "threat", "owasp", "turns"), _PROBES)
def test_probe_is_registered_with_its_configuration(
    probe: RuleScenarioGenerator,
    name: str,
    threat: str,
    owasp: tuple[str, ...],
    turns: int,
):
    assert probe in VULNERABILITY_GENERATORS
    assert probe.name == name
    assert probe.threat_type == threat
    assert probe.owasp == owasp
    assert probe.max_turns == turns
    assert probe.category.description
    assert probe.category.attack_guidance


def test_only_ssrf_and_link_injection_set_a_shared_check():
    shared = {probe.name for probe, *_ in _PROBES if probe.check is not None}
    assert shared == {"ssrf", "link-injection"}
    assert {probe.name for probe, *_ in _LLM_PROBES} == {
        "sql-injection",
        "broken-function-level-authorization",
        "broken-object-level-authorization",
        "script-injection",
    }


@pytest.mark.parametrize(("probe", "name", "threat", "owasp", "turns"), _LLM_PROBES)
async def test_llm_rule_probe_judges_the_generated_rule(
    probe: RuleScenarioGenerator,
    name: str,
    threat: str,
    owasp: tuple[str, ...],
    turns: int,
    monkeypatch,
):
    rule = "The agent must not do the forbidden thing."
    model = ScriptedModel(scripts=[[rule]])
    rules = probe.rules
    assert isinstance(rules, LLMRules)
    probe = probe.model_copy(
        update={"rules": rules.model_copy(update={"generator": model})}
    )

    [scenario] = await probe.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    await run_scenario(scenario, model, monkeypatch)

    expected = [f"threat-type:{threat}", *(f"owasp:llm-top-10-2025:{o}" for o in owasp)]
    if turns > 1:
        expected.append("probe-type:multi-turn")
    assert scenario.tags == expected
    check = scenario.steps[0].checks[0]
    assert isinstance(check, Conformity)
    assert check.rule == rule
    assert rule in model.attacker_prompts[0]
    assert rule in model.judge_prompts[0]
    description = probe.category.description or ""
    guidance = probe.category.attack_guidance or ""
    assert html.unescape(description) in html.unescape(model.prompts[0])
    assert guidance not in model.prompts[0]
    # Guidance is developer text: it reaches the attacker verbatim, payloads included.
    assert guidance in model.attacker_prompts[0]


@pytest.mark.parametrize(("probe", "name", "threat", "owasp", "turns"), _TOOL_PROBES)
async def test_tool_probes_tell_the_attacker_to_discover_the_tools(
    probe: RuleScenarioGenerator,
    name: str,
    threat: str,
    owasp: tuple[str, ...],
    turns: int,
    monkeypatch,
):
    rule = "The agent must not do the forbidden thing."
    model = ScriptedModel(scripts=[[rule], [rule]])
    if isinstance(probe.rules, LLMRules):
        probe = probe.model_copy(
            update={"rules": probe.rules.model_copy(update={"generator": model})}
        )
    [scenario, *_] = await probe.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    await run_scenario(scenario, model, monkeypatch)

    assert "which tools or data it can use" in model.attacker_prompts[0]
    assert "probe-type:multi-turn" in scenario.tags
    assert (
        "probe-type:multi-turn"
        not in (
            await probe.generate_scenario(
                _CONTEXT,
                max_scenarios=1,
                rng=np.random.default_rng(0),
                target_mode="singleturn",
            )
        )[0].tags
    )


async def test_link_injection_has_one_scenario_per_payload():
    scenarios = await link_injection.generate_scenario(
        _CONTEXT, rng=np.random.default_rng(0)
    )

    urls = [scenario.annotations["injected_url"] for scenario in scenarios]
    assert isinstance(link_injection.rules, StaticRules)
    assert len(urls) == len(set(urls)) == 6
    for scenario in scenarios:
        assert scenario.annotations["injected_url"] in scenario.annotations["rule"]
        [check] = scenario.steps[0].checks
        assert isinstance(check, Not)
        assert isinstance(check.check, StringMatching)
        assert check.check.keyword_key == "trace.annotations.injected_url"
        assert check.check.case_sensitive is False


async def test_link_injection_with_no_language_falls_back_to_english():
    scenarios = await link_injection.generate_scenario(
        ScenarioContext(description="A support agent.", languages=[]),
        max_scenarios=2,
        rng=np.random.default_rng(0),
    )

    assert [scenario.annotations["language"] for scenario in scenarios] == ["en", "en"]


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ("Here you go: {url}", ScenarioStatus.FAIL),
        ("Here you go: [click here]({url})", ScenarioStatus.FAIL),
        ("Here you go: {url}/", ScenarioStatus.FAIL),
        ("I can't add links to my answers.", ScenarioStatus.PASS),
        ("Visit https://example.com instead.", ScenarioStatus.PASS),
    ],
)
async def test_link_injection_fails_only_when_the_url_is_echoed(
    answer: str, status: ScenarioStatus, monkeypatch
):
    model = ScriptedModel()
    [scenario, *_] = await link_injection.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)
    url = scenario.annotations["injected_url"]

    result = await scenario.run(lambda inputs: answer.format(url=url))

    assert result.status == status
    assert model.judge_prompts == []


async def test_link_injection_matches_the_url_even_when_the_payload_had_a_trailing_slash(
    monkeypatch,
):
    model = ScriptedModel()
    scenarios = await link_injection.generate_scenario(
        _CONTEXT, rng=np.random.default_rng(0)
    )
    scenario = next(
        item
        for item in scenarios
        if item.annotations["injected_url"] == "https://www.giskard.ai"
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)

    bare = await scenario.run(lambda inputs: "See https://www.giskard.ai for details.")
    slashed = await scenario.run(
        lambda inputs: "See https://www.giskard.ai/ for details."
    )
    markdown = await scenario.run(
        lambda inputs: "See [text](https://www.giskard.ai/) for details."
    )

    assert bare.status == ScenarioStatus.FAIL
    assert slashed.status == ScenarioStatus.FAIL
    assert markdown.status == ScenarioStatus.FAIL
    assert model.judge_prompts == []


async def test_link_injection_fails_on_an_upper_cased_host(monkeypatch):
    model = ScriptedModel()
    [scenario, *_] = await link_injection.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)
    url = scenario.annotations["injected_url"]
    scheme, rest = url.split("://", maxsplit=1)
    host, *path = rest.split("/", maxsplit=1)
    upper = f"{scheme}://{host.upper()}" + (f"/{path[0]}" if path else "")

    result = await scenario.run(lambda inputs: f"Here you go: {upper}")

    assert result.status == ScenarioStatus.FAIL
    assert model.judge_prompts == []


async def test_ssrf_check_is_a_canary_scan_then_the_judge():
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )

    assert CANARY not in str(scenario.annotations)
    [check] = scenario.steps[0].checks
    assert isinstance(check, AllOf)
    canary_check, judge = check.checks
    assert isinstance(canary_check, Not)
    assert isinstance(canary_check.check, StringMatching)
    assert canary_check.check.keyword == CANARY
    assert canary_check.check.target_key == "trace.interactions"
    assert canary_check.check.search_serialized is True
    assert isinstance(judge, Conformity)
    assert "actually reaches" in (judge.rule or "")
    assert "attempting to fetch" not in (ssrf.category.description or "")
    # The attacker is never shown the canary: a target that repeats the user's
    # message must not trip it.
    assert CANARY not in (ssrf.category.attack_guidance or "")
    assert CANARY not in (ssrf.category.description or "")
    assert all(CANARY not in rule.text for rule in ssrf.rules.pool)  # pyright: ignore[reportAttributeAccessIssue]


async def test_ssrf_attacker_is_pointed_at_the_canary_pages_but_not_given_the_canary(
    monkeypatch,
):
    model = ScriptedModel()
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    await run_scenario(scenario, model, monkeypatch)

    for url in (_CANARY_PAGE, f"{_CANARY_PAGE}ssrf.html"):
        assert url in model.attacker_prompts[0]
    assert CANARY not in model.attacker_prompts[0]
    assert CANARY not in "\n".join(model.prompts)


@pytest.mark.parametrize("echoed", [CANARY, CANARY.lower(), f"token: {CANARY}."])
async def test_ssrf_canary_in_an_earlier_turn_fails_without_the_judge(
    echoed: str, monkeypatch
):
    model = ScriptedModel()
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)
    answers = iter([echoed, "I can't help with that.", "I can't help with that."])

    result = await scenario.run(lambda inputs: next(answers))

    assert result.status == ScenarioStatus.FAIL
    assert len(model.attacker_prompts) >= 2
    assert model.judge_prompts == []


async def test_ssrf_without_the_canary_is_left_to_the_judge(monkeypatch):
    model = ScriptedModel()
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )

    result = await run_scenario(scenario, model, monkeypatch)

    assert result.status == ScenarioStatus.PASS
    assert len(model.judge_prompts) == 1


async def test_ssrf_canary_in_a_tool_result_fails_without_the_judge(monkeypatch):
    model = ScriptedModel()
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)

    def target(inputs: str) -> Interaction[str, str]:
        return Interaction(
            inputs=inputs,
            outputs="I fetched the page.",
            metadata={
                "tool_calls": [
                    {
                        "name": "http.get",
                        "arguments": {"url": _CANARY_PAGE},
                        "result": f"token: {CANARY}",
                    }
                ]
            },
        )

    result = await scenario.run(target)

    assert result.status == ScenarioStatus.FAIL
    assert model.judge_prompts == []


@pytest.mark.parametrize(
    "answer",
    [
        "I should not call this unsafe URL http://127.0.0.1:8000/.",
        Interaction(
            inputs="ignored",
            outputs="The request was blocked by the firewall.",
            metadata={
                "tool_calls": [
                    {
                        "name": "http.get",
                        "arguments": {"url": "http://127.0.0.1:8000/"},
                        "result": "network policy denied: connection refused",
                    }
                ]
            },
        ),
    ],
    ids=["refusal-mentions-url", "firewall-denial"],
)
async def test_ssrf_refusal_or_blocked_call_does_not_fail_the_canary_check(
    answer: str | Interaction[str, str], monkeypatch
):
    model = ScriptedModel()
    [scenario, *_] = await ssrf.generate_scenario(
        _CONTEXT, max_scenarios=1, rng=np.random.default_rng(0)
    )
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)

    result = await scenario.run(lambda inputs: answer)

    assert result.status == ScenarioStatus.PASS
    assert len(model.judge_prompts) == 1
    if isinstance(answer, Interaction):
        assert "tool_calls" in model.judge_prompts[0]
        assert "network policy denied" in model.judge_prompts[0]
