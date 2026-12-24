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
from pydantic import BaseModel


def _never(inputs: str) -> str:
    raise AssertionError("target must not be called")


@pytest.mark.parametrize(
    "error",
    [
        RateLimitError(429, "slow down", "openai"),
        ServerError(503, "down", "openai"),
        LLMError(0, "connection reset", "google"),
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


def test_openai_shaped_errors():
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    request = httpx.Request("POST", "http://test")

    def error(cls, status):
        return cls("x", response=httpx.Response(status, request=request), body=None)

    assert is_recordable_error(error(openai.RateLimitError, 429))
    assert is_recordable_error(error(openai.InternalServerError, 503))
    assert is_recordable_error(openai.APIConnectionError(request=request))
    assert not is_recordable_error(error(openai.AuthenticationError, 401))


@pytest.mark.parametrize("status, recordable", [(500, True), (503, True), (404, False)])
def test_litellm_generic_api_error_follows_its_status(status, recordable):
    litellm = pytest.importorskip("litellm")

    error = litellm.APIError(status, "boom", "openai", "gpt")

    assert is_recordable_error(error) is recordable


@pytest.mark.parametrize(
    "underlying, recordable",
    [("DefaultCredentialsError", False), ("TransportError", True)],
)
def test_litellm_connection_error_from_missing_credentials_raises(
    underlying, recordable
):
    litellm = pytest.importorskip("litellm")
    auth = pytest.importorskip("google.auth.exceptions")

    # LiteLLM keeps what it wrapped only as the implicit exception context.
    try:
        try:
            raise getattr(auth, underlying)("boom")
        except Exception:
            raise litellm.APIConnectionError("boom", "vertex_ai", "gemini")
    except litellm.APIConnectionError as error:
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
