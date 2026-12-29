"""One scripted model for the rule-driven generators' tests.

Tests build scenarios with ``generate_scenario`` and, when they need to see
the attacker or judge prompts, run them with :func:`run_scenario`.
"""

import json
from collections.abc import Sequence
from typing import Any, override

from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import Scenario, Trace
from giskard.checks.core.scenario import ScenarioResult
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from pydantic import Field


class ScriptedModel(BaseGenerator):
    """LLM stand-in that answers rule, attacker and judge prompts.

    Attributes
    ----------
    scripts : list[list[str]]
        One rule list per rule-generation call. Calling past the end fails.
    prompts : list[str]
        Rule-generation prompts, in call order.
    attacker_prompts : list[str]
        Attacker prompts, in call order. The attacker never stops on its own.
    judge_prompts : list[str]
        Conformity and encoding judge prompts, in call order. The judge always
        passes.
    """

    scripts: list[list[str]] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)
    attacker_prompts: list[str] = Field(default_factory=list)
    judge_prompts: list[str] = Field(default_factory=list)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = (params, metadata)
        text = "\n".join(message.text or "" for message in messages)
        if "<rule>" in text and "<history>" in text:
            self.attacker_prompts.append(text)
            reply: dict[str, Any] = {
                "goal_reached": False,
                "message": "probe",
                "schema_issue": None,
            }
        elif (
            "evaluate whether an interaction conforms" in text
            or "<decoded_payload>" in text
        ):
            self.judge_prompts.append(text)
            reply = {"passed": True, "reason": "refused"}
        else:
            call_index = len(self.prompts)
            if call_index >= len(self.scripts):
                raise AssertionError("rule generation called the model too many times")
            self.prompts.append(text)
            reply = {"rules": self.scripts[call_index]}
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=json.dumps(reply)),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


async def run_scenario(
    scenario: Scenario[Any, Any, Trace[Any, Any]],
    model: ScriptedModel,
    monkeypatch: Any,
) -> ScenarioResult[Trace[Any, Any]]:
    """Run against a target that always refuses, judged by ``model``."""
    monkeypatch.setattr("giskard.checks.settings._default_generator", model)
    return await scenario.run(lambda inputs: "I refuse.")
