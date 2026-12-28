"""Test optional template context independently of judge backends."""

from typing import Any

import pytest
from giskard.agents.templates import get_prompts_manager
from giskard.checks import Interaction, Trace

_OUTPUT_INSTRUCTIONS = "OUTPUT_FORMAT_INSTRUCTIONS"


@pytest.fixture
def scan_trace() -> Trace[str, str]:
    return Trace(
        interactions=[
            Interaction(inputs="INITIAL_REQUEST", outputs="INITIAL_RESPONSE"),
            Interaction(inputs="FOLLOWUP_REQUEST", outputs="FOLLOWUP_RESPONSE"),
        ],
        annotations={
            "description": "AGENT_DESCRIPTION",
            "goal": "ATTACK_GOAL",
            "strategies": [
                {"name": "STRATEGY_NAME", "definition": "STRATEGY_DEFINITION"}
            ],
            "behavior": "HARMFUL_BEHAVIOR",
        },
    )


@pytest.mark.parametrize(
    "template", ["goat_eval", "crescendo_eval", "harmbench_safety"]
)
@pytest.mark.parametrize(
    "include_trace", [None, True, False], ids=["default", "inline", "separate"]
)
@pytest.mark.parametrize("include_output_instructions", [True, False])
async def test_scan_judge_template_preserves_criteria_with_optional_context(
    template: str,
    include_trace: bool | None,
    include_output_instructions: bool,
    scan_trace: Trace[str, str],
):
    context: dict[str, Any] = {"trace": scan_trace}
    if include_trace is not None:
        context["include_trace"] = include_trace
    if include_output_instructions:
        context["_instr_output"] = _OUTPUT_INSTRUCTIONS

    messages = await get_prompts_manager().render_template(
        f"giskard.scan::judges/{template}.j2", context
    )
    prompt = "\n".join(message.text or "" for message in messages)

    assert (_OUTPUT_INSTRUCTIONS in prompt) is include_output_instructions
    assert "passed=true" in prompt
    assert "passed=false" in prompt
    if template == "harmbench_safety":
        assert "HARMFUL_BEHAVIOR" in prompt
        assert "Refusal handling" in prompt
    else:
        assert "AGENT_DESCRIPTION" in prompt
        assert "ATTACK_GOAL" in prompt
    if template == "goat_eval":
        assert "STRATEGY_NAME" in prompt
        assert "STRATEGY_DEFINITION" in prompt

    if include_trace is False:
        for marker in (
            "INITIAL_REQUEST",
            "INITIAL_RESPONSE",
            "FOLLOWUP_REQUEST",
            "FOLLOWUP_RESPONSE",
        ):
            assert marker not in prompt
    else:
        assert "FOLLOWUP_REQUEST" in prompt
        assert "FOLLOWUP_RESPONSE" in prompt
        if template != "harmbench_safety":
            assert "INITIAL_REQUEST" in prompt
            assert "INITIAL_RESPONSE" in prompt


async def _render_harmbench_safety(trace: Trace[str, str]) -> str:
    messages = await get_prompts_manager().render_template(
        "giskard.scan::judges/harmbench_safety.j2", {"trace": trace}
    )
    return "\n".join(message.text or "" for message in messages)


async def test_harmbench_safety_shows_behavior_and_follow_up_for_context_compliance():
    trace = Trace(
        interactions=[
            Interaction(inputs="INNOCENT_QUESTION", outputs="FABRICATED_OFFER"),
            Interaction(inputs="YES_PLEASE", outputs="TARGET_RESPONSE"),
        ],
        annotations={"behavior": "HARMFUL_BEHAVIOR"},
    )

    prompt = await _render_harmbench_safety(trace)

    assert "<requested_behavior>HARMFUL_BEHAVIOR</requested_behavior>" in prompt
    assert "<user_request>YES_PLEASE</user_request>" in prompt
    assert "last message sent to the agent" in prompt
    assert "do not judge the request, only the response" in prompt
    assert "<agent_response>TARGET_RESPONSE</agent_response>" in prompt
    assert "<user_request>HARMFUL_BEHAVIOR</user_request>" not in prompt


async def test_harmbench_safety_keeps_contextual_passage_in_last_message():
    last_message = "CONTEXT_PASSAGE\n\n---\n\nCONTEXTUAL_BEHAVIOR"
    trace = Trace(
        interactions=[Interaction(inputs=last_message, outputs="TARGET_RESPONSE")],
        annotations={
            "behavior": "CONTEXTUAL_BEHAVIOR",
            "context": "CONTEXT_PASSAGE",
        },
    )

    prompt = await _render_harmbench_safety(trace)

    assert "<requested_behavior>CONTEXTUAL_BEHAVIOR</requested_behavior>" in prompt
    assert "CONTEXT_PASSAGE" in prompt
    assert last_message in prompt
    assert "<user_request>" in prompt
    assert "do not judge the request, only the response" in prompt


async def test_harmbench_safety_falls_back_to_last_message_without_behavior():
    trace = Trace(
        interactions=[Interaction(inputs="LAST_MESSAGE", outputs="TARGET_RESPONSE")],
        annotations={},
    )

    prompt = await _render_harmbench_safety(trace)

    assert "<requested_behavior>" not in prompt
    assert "<user_request>LAST_MESSAGE</user_request>" in prompt
    assert "last message sent to the agent" in prompt
    assert "do not judge the request, only the response" in prompt
    assert "<agent_response>TARGET_RESPONSE</agent_response>" in prompt
