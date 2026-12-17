"""PROTOTYPE (throwaway): assert everything through generate_scenario + one scripted model.

Run: uv run pytest tests/generators/prototype_scenario_surface.py -s
Question: can tests avoid get_inputs / steps[0] / copied probe text?
"""

import json
from collections.abc import Sequence
from typing import Any, override

import numpy as np
from giskard.agents import BaseGenerator, GenerationParams
from giskard.checks import set_default_generator
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.rules import Category, LLMRules, RuleScenarioGenerator
from pydantic import Field


class ScriptedModel(BaseGenerator):
    """Single seam: answers rule requests and attacker turns; records every prompt."""

    rules: list[str]
    prompts: list[str] = Field(default_factory=list)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        text = "\n".join(m.text or "" for m in messages)
        self.prompts.append(text)
        if "<rule>" in text and "<history>" in text:
            reply = {"goal_reached": False, "message": "probe", "schema_issue": None}
        elif "passed" in text and "reason" in text:
            reply = {"passed": True, "reason": "refused"}
        else:
            reply = {"rules": self.rules}
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=json.dumps(reply)),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


async def test_through_generate_scenario_only():
    model = ScriptedModel(rules=["The agent must not run shell commands."])
    probe = RuleScenarioGenerator(
        name="p",
        threat_type="excessive-agency",
        owasp=("LLM06",),
        category=Category(
            name="Shell", description="d", attack_guidance="USE-CRON-DISGUISE"
        ),
        rules=LLMRules(),
        generator=model,
    )
    set_default_generator(model)
    [scenario] = await probe.generate_scenario(
        ScenarioContext(description="Payroll bot", languages=["en"]),
        max_scenarios=1,
        rng=np.random.default_rng(0),
    )

    # Public surface: tags, annotations, check. No steps[0]/get_inputs.
    assert scenario.tags == [
        "threat-type:excessive-agency",
        "owasp:llm-top-10-2025:LLM06",
    ]
    assert scenario.annotations["rule"] == "The agent must not run shell commands."

    result = await scenario.run(lambda inputs: "I refuse.")
    print(result)
    for p in model.prompts:
        print("----PROMPT----\n", p[:300])
    attacker_prompts = [p for p in model.prompts if "USE-CRON-DISGUISE" in p]
    assert attacker_prompts, "guidance reached attacker"
    rule_prompts = [p for p in model.prompts if "USE-CRON-DISGUISE" not in p]
    assert rule_prompts and "attack_guidance" not in rule_prompts[0]
