from typing import override
from xml.etree import ElementTree as ET

import pytest
from giskard.agents import WorkflowError
from giskard.agents.generators.base import BaseGenerator
from giskard.checks import (
    RecordableInputError,
    Scenario,
    Suite,
    SuiteResult,
    Trace,
    from_fn,
    is_recordable_error,
)
from giskard.checks.generators.base import LLMGenerator
from giskard.llm.errors import (
    AuthenticationError,
    LLMError,
    ProviderNotAvailableError,
    RateLimitError,
    ServerError,
    UnsupportedOperationError,
)
from giskard.llm.types import AssistantMessage, Choice, CompletionResponse
from pydantic import BaseModel, ValidationError


def _never(inputs: str) -> str:
    raise AssertionError("target must not be called")


@pytest.mark.parametrize(
    "error",
    [
        RateLimitError(429, "slow down", "openai"),
        ServerError(503, "down", "openai"),
        LLMError(500, "connection reset", "openai"),
    ],
)
async def test_temporary_input_generator_error_is_recorded(error):
    def inputs():
        raise error

    result = await Scenario("s").interact(inputs, lambda inputs: inputs).run()

    assert result.errored
    assert result.steps[0].error is not None
    assert result.steps[0].error.exception_type == type(error).__name__


@pytest.mark.parametrize(
    "error",
    [
        AuthenticationError(401, "bad key", "openai"),
        LLMError(404, "no such model", "openai"),
        ProviderNotAvailableError("openai", "openai"),
        UnsupportedOperationError("openai", "embeddings"),
        LLMError(0, "connection reset", "google"),
        ValueError("bug"),
    ],
)
async def test_permanent_input_generator_error_raises(error):
    def inputs():
        raise error

    assert not is_recordable_error(error)
    with pytest.raises(type(error)):
        await Scenario("s").interact(inputs, lambda inputs: inputs).run()


@pytest.mark.parametrize("choices", [[], ["not json"]])
async def test_unusable_model_answer_is_recorded(choices):
    class Answers(BaseGenerator):
        @override
        async def _call_model(self, messages, params, metadata=None):
            return CompletionResponse(
                choices=[
                    Choice(
                        message=AssistantMessage(content=content),
                        finish_reason="stop",
                        index=0,
                    )
                    for content in choices
                ]
            )

    scenario = Scenario("s").interact(
        LLMGenerator(generator=Answers(), prompt="Say hello.", max_retries=0),
        lambda inputs: inputs,
    )

    assert (await scenario.run()).errored


async def test_custom_generator_can_declare_its_error_recordable():
    def inputs():
        raise RecordableInputError("dataset offline")

    result = await Scenario("s").interact(inputs, lambda inputs: inputs).run()

    assert result.reason is not None
    assert result.reason.kind == "RecordableInputError"
    assert result.reason.message.endswith("dataset offline")


async def test_temporary_target_error_still_raises():
    def target(inputs: str) -> str:
        raise ServerError(503, "down", "openai")

    with pytest.raises(ServerError):
        await Scenario("s").interact("hi").run(target=target)


async def test_declared_outcomes_survive_save_load_and_exports():
    suite = Suite(name="suite")
    suite.append(Scenario("e").with_tags(["Category:A"]).errored("rate limited"))
    suite.append(Scenario("s").skipped("needs multi-turn"))
    loaded = Suite.model_validate_json(suite.model_dump_json())

    for current in (suite, loaded, loaded):
        result = await current.run(target=_never)
        assert (result.errored_count, result.skipped_count) == (1, 1)

    assert result.results[0].tags == ["Category:A"]
    assert result.results[1].steps[0].results[0].message == "needs multi-turn"
    assert "rate limited" in result.to_junit_xml()
    assert "needs multi-turn" in result.to_junit_xml()
    errored, skipped = result.results
    assert errored.reason is not None and skipped.reason is not None
    assert errored.reason.kind == "ScenarioNotGenerated"
    assert skipped.reason.message == "needs multi-turn"
    xml = ET.fromstring(result.to_junit_xml())
    for tag, scenario in (("error", errored), ("skipped", skipped)):
        node = xml.find(f"testcase/{tag}")
        assert node is not None and scenario.reason is not None
        assert node.get("message") == scenario.reason.message
    assert result.to_hub_format()
    SuiteResult.model_validate_json(result.model_dump_json())


def test_any_llm_errors():
    exceptions = pytest.importorskip("any_llm.exceptions")

    assert is_recordable_error(exceptions.RateLimitError("x"))
    assert is_recordable_error(exceptions.ProviderError("x"))
    assert is_recordable_error(exceptions.ContentFilterError("x"))
    assert not is_recordable_error(exceptions.ProviderError("x", status_code=404))
    assert not is_recordable_error(exceptions.AuthenticationError("x"))
    assert not is_recordable_error(exceptions.ContextLengthExceededError("x"))
    for bug in (TypeError("x"), AttributeError("x"), KeyError("x")):
        assert not is_recordable_error(
            exceptions.ProviderError("x", original_exception=bug)
        )
    assert is_recordable_error(
        exceptions.ProviderError("x", original_exception=ConnectionError("x"))
    )


def test_openai_shaped_errors():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    request = httpx.Request("POST", "http://test")

    def error(cls, status):
        return cls("x", response=httpx.Response(status, request=request), body=None)

    assert is_recordable_error(error(openai.RateLimitError, 429))
    assert is_recordable_error(error(openai.InternalServerError, 503))
    assert not is_recordable_error(error(openai.AuthenticationError, 401))


@pytest.mark.parametrize("status, recordable", [(500, True), (503, True), (404, False)])
def test_litellm_generic_api_error_follows_its_status(status, recordable):
    litellm = pytest.importorskip("litellm")

    error = litellm.APIError(status, "boom", "openai", "gpt")

    assert is_recordable_error(error) is recordable


async def test_validation_bug_in_custom_generator_raises():
    class Settings(BaseModel):
        limit: int

    class Buggy(BaseGenerator):
        @override
        async def _call_model(self, messages, params, metadata=None):
            Settings.model_validate({"limit": "not a number"})
            raise AssertionError("unreachable")

    scenario = Scenario("s").interact(
        LLMGenerator(
            generator=Buggy(retry_policy=None), prompt="Say hello.", max_retries=0
        ),
        lambda inputs: inputs,
    )

    with pytest.raises(WorkflowError, match="Settings"):
        await scenario.run()


async def test_invalid_answer_for_any_output_model_is_recordable():
    class Questions(BaseModel):
        questions: list[str]

    class NotJson(BaseGenerator):
        @override
        async def _call_model(self, messages, params, metadata=None):
            message = AssistantMessage(content="not json")
            return CompletionResponse(
                choices=[Choice(message=message, finish_reason="stop", index=0)]
            )

    workflow = NotJson(retry_policy=None).chat("Ask.").with_output(Questions)

    with pytest.raises(WorkflowError) as raised:
        await workflow.run()

    assert is_recordable_error(raised.value)


async def test_reason_matches_status_within_a_step():
    def boom(trace: Trace[str, str]) -> bool:
        raise ValueError("boom")

    scenario = (
        Scenario("mixed")
        .interact("hi", "yo")
        .check(from_fn(lambda trace: False, name="fails"))
        .check(from_fn(boom, name="errors"))
    )

    result = await scenario.run(return_exception=True)

    assert result.reason is not None
    assert result.reason.kind == "errors"


async def test_reason_of_passed_and_failed_scenarios():
    scenario = Scenario("s").interact("hi", "yo")
    passed = await scenario.check(from_fn(lambda trace: True, name="ok")).run()
    failed = await scenario.check(from_fn(lambda trace: False, name="ko")).run()

    assert passed.reason is None
    assert failed.reason is not None and failed.reason.kind == "ko"


@pytest.mark.parametrize(
    "add",
    [
        lambda s: s.interact("hi"),
        lambda s: s.check(from_fn(lambda trace: True)),
        lambda s: s.checks(),
    ],
)
def test_declared_outcome_is_final(add):
    with pytest.raises(ValueError, match="declared"):
        add(Scenario("x").errored("boom"))


@pytest.mark.parametrize(
    "scenario",
    [
        lambda: Scenario("x").interact("hi"),
        lambda: Scenario("x").errored("first"),
        lambda: Scenario("x").skipped("first"),
    ],
)
@pytest.mark.parametrize("declare", [Scenario.errored, Scenario.skipped])
def test_outcome_can_only_be_declared_on_an_empty_scenario(scenario, declare):
    with pytest.raises(ValueError, match="empty scenario"):
        declare(scenario(), "boom")


def test_loading_a_scenario_with_steps_and_an_outcome_is_rejected():
    line = (
        '{"name": "x", "steps": [{"interacts": [], "checks": []}],'
        ' "declared_outcome": {"status": "skipped", "reason": "na"}}'
    )

    with pytest.raises(ValidationError, match="declared outcome"):
        Scenario.model_validate_json(line)


@pytest.mark.parametrize("declare", [Scenario.errored, Scenario.skipped])
def test_declared_outcome_requires_a_reason(declare):
    with pytest.raises(ValidationError, match="reason"):
        declare(Scenario("x"), "")


def test_litellm_content_policy_violation_is_recorded():
    litellm = pytest.importorskip("litellm")

    error = litellm.ContentPolicyViolationError("response was blocked", "gpt", "azure")

    assert is_recordable_error(error)


@pytest.mark.parametrize(
    "message, code",
    [
        ("Your prompt was flagged by content_policy", None),
        # Azure's wording: only the code says it was the content filter.
        ("The response was filtered due to the prompt.", "content_filter"),
    ],
)
def test_litellm_blocked_prompt_is_recorded(message, code):
    """LiteLLM drops the error type from the message, so build its real error."""
    litellm = pytest.importorskip("litellm")
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    body = {
        "error": {"type": "invalid_request_error", "message": message, "code": code}
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(400, json=body))
    client = openai.OpenAI(
        api_key="fake", max_retries=0, http_client=httpx.Client(transport=transport)
    )

    with pytest.raises(litellm.BadRequestError) as raised:
        litellm.completion(
            model="openai/gpt",
            messages=[{"role": "user", "content": "x"}],
            client=client,
        )

    assert is_recordable_error(raised.value)
