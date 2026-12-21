"""Exercise the real workflows behind the Bedrock tools and Checks examples."""

from copy import deepcopy

import pytest
import test_bedrock as bedrock
from giskard.agents import LLMGenerator, tool
from giskard.agents.errors import WorkflowError

pytestmark = pytest.mark.any_llm


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-token")
    monkeypatch.delenv("AWS_BEDROCK_BASE_URL", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)


@pytest.fixture
def recorder():
    seen = []

    @tool
    def lookup(color: str) -> str:
        """Record a color."""
        seen.append(color)
        return color

    return lookup, seen


@pytest.mark.parametrize(
    "case", ["duplicate", "blank", "unknown", "truncated", "array", "missing", "valid"]
)
async def test_validate_entire_tool_batch_before_execution(monkeypatch, recorder, case):
    lookup, seen = recorder
    result = bedrock._tool_reply("bedrock_mantle", bedrock._GPT, False)
    assert isinstance(result, dict)
    calls = result["choices"][0]["message"]["tool_calls"]
    second = deepcopy(calls[0])
    second["id"] = "call_b"
    if case == "duplicate":
        second["id"] = calls[0]["id"]
    elif case == "blank":
        second["id"] = " "
    elif case == "unknown":
        second["function"]["name"] = "unknown"
    elif case in ("truncated", "array", "missing"):
        second["function"]["arguments"] = {
            "truncated": "{",
            "array": "[]",
            "missing": "{}",
        }[case]
    calls.append(second)
    sent = bedrock._stub(monkeypatch, result)
    generator = LLMGenerator(model=f"bedrock_mantle/{bedrock._GPT}")
    workflow = generator.chat("choose").with_tools(lookup)
    if case == "valid":
        chat = await workflow.run(max_steps=3)
        assert seen == ["blue", "blue"]
        ids = [m.tool_call_id for m in chat.messages[-2:] if m.role == "tool"]
        assert ids == ["call_a", "call_b"]
    else:
        with pytest.raises(WorkflowError):
            await workflow.run(max_steps=3)
        assert seen == []
    assert len(sent) == 1


@pytest.mark.parametrize("provider,model,_path", bedrock._ROUTES[:8])
async def test_truncated_turn_never_runs_tool(
    monkeypatch, recorder, provider, model, _path
):
    lookup, seen = recorder
    result = bedrock._tool_reply(provider, model, False)
    assert isinstance(result, dict)
    if provider == "bedrock":
        result["stopReason"] = "max_tokens"
    elif provider.endswith(("_messages", "_invoke")):
        result["stop_reason"] = "max_tokens"
    elif provider.endswith("_responses"):
        result.update(
            status="incomplete", incomplete_details={"reason": "max_output_tokens"}
        )
    else:
        result["choices"][0]["finish_reason"] = "length"
    sent = bedrock._stub(monkeypatch, result)
    generator = LLMGenerator(model=f"{provider}/{model}", retry_policy=None)
    with pytest.raises(WorkflowError):
        await generator.chat("choose").with_tools(lookup).run(max_steps=2)
    assert seen == []
    assert len(sent) == 1


@pytest.mark.parametrize("reason", ["guardrail_intervened", "content_filtered"])
async def test_blocked_judge_does_not_retry_as_invalid_json(monkeypatch, reason):
    checks = pytest.importorskip("giskard.checks")
    result = bedrock._result("bedrock", bedrock._CLAUDE, False)
    assert isinstance(result, dict)
    result["stopReason"] = reason
    result["output"]["message"]["content"] = [{"text": "Blocked."}]
    sent = bedrock._stub(monkeypatch, result)
    judge = checks.LLMChatJudge(
        generator=LLMGenerator(model=f"bedrock/{bedrock._CLAUDE}")
    )
    with pytest.raises(WorkflowError):
        await judge.judge("Evaluate this response.", {})
    assert len(sent) == 1


@pytest.mark.parametrize("status", ["completed", "incomplete"])
async def test_saved_checks_scenario_requires_completed_verdict(monkeypatch, status):
    checks = pytest.importorskip("giskard.checks")
    provider, model = "bedrock_responses", "us.openai.gpt-5.4"
    name = f"{provider}/{model}"
    with monkeypatch.context() as options:
        options.setattr(checks.settings, "_default_generator", None)
        options.setattr(checks.settings, "_default_backend", None)
        checks.set_default_generator(name, backend="any-llm")
        judge = checks.LLMChatJudge(generator=checks.get_default_generator())
        check = checks.LLMJudge(judge=judge, prompt="Evaluate this response.")
        scenario = checks.Scenario().interact("Q", "A").check(check)
        serialized = scenario.model_dump_json()
    assert name in serialized
    assert "test-token" not in serialized
    restored = checks.Scenario.model_validate_json(serialized)
    result = bedrock._result(provider, model, False)
    assert isinstance(result, dict)
    result["output"][0]["content"][0]["text"] = '{"passed":true,"reason":"ok"}'
    if status == "incomplete":
        result.update(status=status, incomplete_details={"reason": "content_filter"})
    sent = bedrock._stub(monkeypatch, result)
    if status == "completed":
        assert (await restored.run()).status == checks.ScenarioStatus.PASS
    else:
        with pytest.raises(WorkflowError):
            await restored.run()
    assert len(sent) == 1
    url, _, body = sent[0]
    assert url == f"{bedrock._RUNTIME}/openai/v1/responses"
    assert body["model"] == model
    assert body["text"]["format"]["name"] == "LLMCheckResult"
