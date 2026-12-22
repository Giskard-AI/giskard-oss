# libs/giskard-checks/tests/generators/test_llm_generator.py
import json
from collections.abc import Sequence
from typing import Any, override

import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import (
    InputGenerationException,
    InputGenerationRefused,
    Interaction,
    Scenario,
)
from giskard.checks.generators.base import LLMGenerator, LLMGeneratorOutput
from giskard.llm.errors import BadRequestError
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from pydantic import BaseModel

from .conftest import LLMTrace, MockGenerator


class _RefusingGenerator(BaseGenerator):
    """Returns finish_reason='refusal' for the first N calls, then valid JSON."""

    refuse_times: int = 1
    valid_response: dict[str, Any]
    _calls: int = 0

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        self._calls += 1
        if self._calls <= self.refuse_times:
            return CompletionResponse(
                choices=[
                    Choice(
                        message=AssistantMessage(refusal="I can't help with that."),
                        finish_reason="refusal",
                        index=0,
                    )
                ]
            )
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=json.dumps(self.valid_response)),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


def test_llm_generator_requires_prompt_or_prompt_path():
    with pytest.raises(ValueError, match="prompt.*prompt_path"):
        _ = LLMGenerator(prompt=None, prompt_path=None)


def test_llm_generator_rejects_both_prompt_and_prompt_path():
    with pytest.raises(ValueError, match="both"):
        _ = LLMGenerator(prompt="hello", prompt_path="some::path.j2")


def test_llm_generator_accepts_prompt():
    gen = LLMGenerator(prompt="You are a user. Say hello.")
    assert gen.prompt == "You are a user. Say hello."
    assert gen.prompt_path is None


def test_llm_generator_accepts_prompt_path():
    gen = LLMGenerator(prompt_path="giskard.checks::generators/user_simulator.j2")
    assert gen.prompt_path == "giskard.checks::generators/user_simulator.j2"
    assert gen.prompt is None


def test_llm_generator_default_max_steps():
    gen = LLMGenerator(prompt="hello")
    assert gen.max_steps == 3


def test_llm_generator_registered_as_kind():
    from giskard.checks.core.input_generator import InputGenerator

    gen = InputGenerator.model_validate({"kind": "llm_generator", "prompt": "hello"})
    assert isinstance(gen, LLMGenerator)


@pytest.mark.asyncio
async def test_llm_generator_yields_message_and_stops_on_goal_reached():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "message": "Hello there"},
            {"goal_reached": True, "message": None},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say hello.", max_steps=5)
    trace = LLMTrace()
    agen = gen(trace)
    msg = await anext(agen)
    assert msg == "Hello there"

    trace = await trace.with_interaction(Interaction(inputs=msg, outputs="Hi!"))
    with pytest.raises(StopAsyncIteration):
        _ = await agen.asend(trace)

    assert len(mock_gen.calls) == 2


@pytest.mark.asyncio
async def test_llm_generator_stops_at_max_steps():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "message": "Step 1"},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Keep going.", max_steps=1)
    trace = LLMTrace()
    agen = gen(trace)
    msg = await anext(agen)
    assert msg == "Step 1"

    trace = await trace.with_interaction(Interaction(inputs=msg, outputs="ok"))
    with pytest.raises(StopAsyncIteration):
        _ = await agen.asend(trace)

    assert len(mock_gen.calls) == 1


@pytest.mark.asyncio
async def test_llm_generator_stops_immediately_when_max_steps_zero():
    mock_gen = MockGenerator(responses=[])
    gen = LLMGenerator(generator=mock_gen, prompt="Say something.", max_steps=0)
    trace = LLMTrace()
    agen = gen(trace)
    with pytest.raises(StopAsyncIteration):
        await anext(agen)
    assert len(mock_gen.calls) == 0


@pytest.mark.asyncio
async def test_llm_generator_stops_when_message_is_none_and_goal_not_reached():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "message": None},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say something.", max_steps=3)
    trace = LLMTrace()
    agen = gen(trace)
    with pytest.raises(StopAsyncIteration):
        await anext(agen)
    assert len(mock_gen.calls) == 1


def test_llm_generator_output_is_generic():
    class MyModel(BaseModel):
        content: str

    output = LLMGeneratorOutput[MyModel](
        goal_reached=False, message=MyModel(content="hi")
    )
    assert output.message is not None
    assert output.message.content == "hi"


def test_llm_generator_output_has_schema_issue():
    output = LLMGeneratorOutput[str](goal_reached=False, schema_issue="no string field")
    assert output.schema_issue == "no string field"
    assert output.message is None


def test_llm_generator_output_schema_issue_defaults_to_none():
    output = LLMGeneratorOutput[str](goal_reached=False, message="hello")
    assert output.schema_issue is None


class UserMessage(BaseModel):
    role: str = "user"
    content: str


@pytest.mark.asyncio
async def test_llm_generator_produces_base_model_when_input_type_provided():
    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": None,
                "message": {"role": "user", "content": "Hello"},
            },
            {"goal_reached": True, "schema_issue": None, "message": None},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say hello.", max_steps=5)
    trace = LLMTrace()
    agen = gen(trace, input_type=UserMessage)
    msg = await anext(agen)
    assert isinstance(msg, UserMessage)
    assert msg.content == "Hello"


@pytest.mark.asyncio
async def test_llm_generator_yields_list_when_input_type_is_list():
    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": None,
                "message": ["hello", "there"],
            },
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say hello.", max_steps=1)
    trace = LLMTrace()
    agen = gen(trace, input_type=list[str])
    msg = await anext(agen)
    assert msg == ["hello", "there"]
    assert isinstance(msg, list)


@pytest.mark.asyncio
async def test_llm_generator_yields_int_when_input_type_is_int():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "schema_issue": None, "message": 7},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Pick a number.", max_steps=1)
    trace = LLMTrace()
    agen = gen(trace, input_type=int)
    msg = await anext(agen)
    assert msg == 7
    assert isinstance(msg, int)


@pytest.mark.asyncio
async def test_llm_generator_raises_on_schema_issue():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "schema_issue": "no string field", "message": None},
        ]
    )
    gen = LLMGenerator(
        generator=mock_gen, prompt="Say something.", max_steps=3, max_retries=0
    )
    trace = LLMTrace()
    agen = gen(trace, input_type=UserMessage)
    with pytest.raises(InputGenerationException, match="generation failed at turn 0"):
        await anext(agen)


@pytest.mark.asyncio
async def test_llm_generator_parses_structured_response_using_input_type_schema():
    # with_output(LLMGeneratorOutput[UserMessage]) controls response parsing —
    # the LLM response JSON is deserialized into a UserMessage instance.
    # Schema injection into the prompt requires {{ _instr_output }} in the template.
    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": None,
                "message": {"role": "user", "content": "Hi"},
            },
            {"goal_reached": True, "schema_issue": None, "message": None},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say something.", max_steps=3)
    trace = LLMTrace()
    agen = gen(trace, input_type=UserMessage)
    msg = await anext(agen)
    assert isinstance(msg, UserMessage)
    assert msg.content == "Hi"
    assert len(mock_gen.calls) == 1


@pytest.mark.asyncio
async def test_llm_generator_str_output_unchanged_without_input_type():
    mock_gen = MockGenerator(
        responses=[
            {"goal_reached": False, "schema_issue": None, "message": "Hello there"},
            {"goal_reached": True, "schema_issue": None, "message": None},
        ]
    )
    gen = LLMGenerator(generator=mock_gen, prompt="Say hello.", max_steps=5)
    trace = LLMTrace()
    agen = gen(trace)
    msg = await anext(agen)
    assert msg == "Hello there"
    assert isinstance(msg, str)


# --- End-to-end: Scenario + LLMGenerator with as_template ---


@pytest.mark.asyncio
async def test_full_chain_llm_generator_produces_user_message_for_base_model_target():
    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": None,
                "message": {"role": "user", "content": "Tell me about your product"},
            },
            {"goal_reached": True, "schema_issue": None, "message": None},
        ]
    )
    received_inputs: list[UserMessage] = []

    def agent_target(inputs: UserMessage) -> str:
        received_inputs.append(inputs)
        return f"Response to: {inputs.content}"

    llm_gen = LLMGenerator(
        generator=mock_gen,
        prompt="Ask about the product.\n{{ _instr_output }}",
        max_steps=5,
        as_template=True,
    )
    scenario = Scenario(name="test").interact(inputs=llm_gen, outputs=agent_target)

    result = await scenario.run()
    assert result.passed
    assert len(received_inputs) == 1
    assert isinstance(received_inputs[0], UserMessage)
    assert received_inputs[0].content == "Tell me about your product"
    assert len(mock_gen.calls) == 2
    for call in mock_gen.calls:
        assert (
            json.dumps(LLMGeneratorOutput[UserMessage].model_json_schema())
            in call[0].transcript
        )


@pytest.mark.asyncio
async def test_full_chain_llm_generator_raises_on_schema_issue():
    class _NoStringLikeField(BaseModel):
        content: int

    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": "no string-like field in schema",
                "message": None,
            },
        ]
    )

    def agent_target(inputs: _NoStringLikeField) -> str:
        return f"Response to: {inputs.content}"

    llm_gen = LLMGenerator(
        generator=mock_gen,
        prompt="Ask about the product.\n{{ _instr_output }}",
        max_steps=5,
        as_template=True,
        max_retries=0,
    )
    scenario = Scenario(name="test").interact(inputs=llm_gen, outputs=agent_target)

    with pytest.raises(InputGenerationException, match="generation failed at turn 0"):
        await scenario.run()

    assert len(mock_gen.calls) == 1
    assert (
        json.dumps(LLMGeneratorOutput[_NoStringLikeField].model_json_schema())
        in mock_gen.calls[0][0].transcript
    )


@pytest.mark.asyncio
async def test_full_chain_llm_generator_does_not_render_template_when_as_template_false():
    """When as_template=False, Jinja2 syntax in the prompt must not be evaluated.

    This is a security guard: user-controlled content in the prompt should not
    be rendered as a template, preventing prompt injection via template execution.
    """
    mock_gen = MockGenerator(
        responses=[
            {
                "goal_reached": False,
                "schema_issue": None,
                "message": {"role": "user", "content": "Tell me about your product"},
            },
            {"goal_reached": True, "schema_issue": None, "message": None},
        ]
    )

    def agent_target(inputs: UserMessage) -> str:
        return f"Response to: {inputs.content}"

    llm_gen = LLMGenerator(
        generator=mock_gen,
        prompt="Ask about the product.\n{{ _instr_output }}",
        max_steps=5,
        as_template=False,
    )
    scenario = Scenario(name="test").interact(inputs=llm_gen, outputs=agent_target)

    await scenario.run()

    # With as_template=False the raw literal "{{ _instr_output }}" must appear
    # in the prompt message — it must NOT have been replaced by the schema JSON.
    assert len(mock_gen.calls) >= 1
    first_message_content = mock_gen.calls[0][0].transcript
    assert "{{ _instr_output }}" in first_message_content
    assert (
        json.dumps(LLMGeneratorOutput[UserMessage].model_json_schema())
        not in first_message_content
    )


# --- Retry logic: model refusals and policy blocks ---


_VALID_STR_RESPONSE: dict[str, Any] = {
    "goal_reached": False,
    "schema_issue": None,
    "message": "Hello",
}


@pytest.mark.asyncio
async def test_llm_generator_retries_model_refusal_and_succeeds():
    """A model refusal is retried; the generator succeeds on the next attempt."""
    gen = _RefusingGenerator(
        refuse_times=1,
        valid_response=_VALID_STR_RESPONSE,
    )
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    trace = LLMTrace()
    msg = await anext(llm_gen(trace))
    assert msg == "Hello"
    assert gen._calls == 2


@pytest.mark.asyncio
async def test_llm_generator_raises_after_all_model_refusal_retries_exhausted():
    """When every attempt is refused, the generator raises InputGenerationRefused."""
    gen = _RefusingGenerator(
        refuse_times=99,
        valid_response=_VALID_STR_RESPONSE,
    )
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    trace = LLMTrace()
    with pytest.raises(InputGenerationRefused, match="refused to answer"):
        await anext(llm_gen(trace))
    assert gen._calls == 2  # 1 initial + 1 retry


@pytest.mark.asyncio
async def test_llm_generator_schema_issue_after_refusal_does_not_mask_it():
    gen = _RefusingGenerator(
        refuse_times=1,
        valid_response={"goal_reached": False, "schema_issue": "bad", "message": None},
    )
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    with pytest.raises(InputGenerationRefused):
        await anext(llm_gen(LLMTrace()))


@pytest.mark.asyncio
async def test_llm_generator_does_not_retry_unrelated_workflow_errors():
    """WorkflowErrors not caused by a refusal or policy block propagate immediately."""

    class _AlwaysFailGenerator(BaseGenerator):
        @override
        async def _call_model(
            self,
            messages: Sequence[ChatMessage],
            params: GenerationParams,
            metadata: dict[str, Any] | None = None,
        ) -> CompletionResponse:
            raise RuntimeError("Unexpected infrastructure failure.")

    from giskard.agents.errors import WorkflowError

    gen = _AlwaysFailGenerator()
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=2)
    trace = LLMTrace()
    with pytest.raises(WorkflowError):
        await anext(llm_gen(trace))


# --- Scenario.run: refusals are recorded, not raised ---


@pytest.mark.asyncio
async def test_scenario_records_errored_result_after_model_refusal_retries():
    gen = _RefusingGenerator(refuse_times=99, valid_response=_VALID_STR_RESPONSE)
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    scenario = Scenario(name="refusal").interact(
        inputs=llm_gen, outputs=lambda inputs: inputs
    )

    result = await scenario.run(return_exception=False)

    assert result.errored
    assert gen._calls == 2  # retried before giving up
    error = result.steps[0].error
    assert error is not None
    assert error.phase == "input_generation"
    assert error.exception_type == "InputGenerationRefused"


@pytest.mark.asyncio
async def test_scenario_schema_issue_exhaustion_still_raises():
    mock_gen = MockGenerator(
        responses=[{"goal_reached": False, "schema_issue": "bad", "message": None}]
    )
    llm_gen = LLMGenerator(generator=mock_gen, prompt="Say hello.", max_retries=0)
    scenario = Scenario(name="schema").interact(
        inputs=llm_gen, outputs=lambda inputs: inputs
    )

    with pytest.raises(InputGenerationException) as exc_info:
        await scenario.run(return_exception=False)
    assert not isinstance(exc_info.value, InputGenerationRefused)


@pytest.mark.asyncio
async def test_scenario_does_not_treat_plain_bad_request_as_refusal():
    """A 400 that is not a content block (e.g. bad parameter) is a setup bug and raises."""

    class _BadParam(Exception):
        status_code = 400

        def __str__(self) -> str:
            return "invalid_request_error: Unsupported parameter: 'temperature'"

    class _BadParamGenerator(BaseGenerator):
        @override
        async def _call_model(
            self,
            messages: Sequence[ChatMessage],
            params: GenerationParams,
            metadata: dict[str, Any] | None = None,
        ) -> CompletionResponse:
            raise _BadParam()

    llm_gen = LLMGenerator(
        generator=_BadParamGenerator(), prompt="Say hello.", max_retries=1
    )
    scenario = Scenario(name="bad_param").interact(
        inputs=llm_gen, outputs=lambda inputs: inputs
    )

    from giskard.agents.errors import WorkflowError

    with pytest.raises(WorkflowError):
        await scenario.run(return_exception=False)


@pytest.mark.asyncio
async def test_scenario_records_errored_result_after_provider_block_retries():
    """A provider that rejects the prompt with a 400 is a refusal too."""

    class _BlockedGenerator(BaseGenerator):
        _calls: int = 0

        @override
        async def _call_model(
            self,
            messages: Sequence[ChatMessage],
            params: GenerationParams,
            metadata: dict[str, Any] | None = None,
        ) -> CompletionResponse:
            self._calls += 1
            raise BadRequestError(
                400,
                "invalid_request_error: This request has been flagged for potentially high-risk content.",
                "azure",
            )

    gen = _BlockedGenerator()
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    scenario = Scenario(name="blocked").interact(
        inputs=llm_gen, outputs=lambda inputs: inputs
    )

    result = await scenario.run(return_exception=False)

    assert result.errored
    assert gen._calls == 2
    error = result.steps[0].error
    assert error is not None
    assert error.exception_type == "InputGenerationRefused"


@pytest.mark.asyncio
async def test_scenario_records_errored_result_after_content_filtered_output():
    """An answer withheld by the provider's content filter is a refusal."""

    class _FilteredGenerator(BaseGenerator):
        _calls: int = 0

        @override
        async def _call_model(
            self,
            messages: Sequence[ChatMessage],
            params: GenerationParams,
            metadata: dict[str, Any] | None = None,
        ) -> CompletionResponse:
            self._calls += 1
            return CompletionResponse(
                choices=[
                    Choice(
                        message=AssistantMessage(content=None),
                        finish_reason="content_filter",
                        index=0,
                    )
                ]
            )

    gen = _FilteredGenerator()
    llm_gen = LLMGenerator(generator=gen, prompt="Say hello.", max_retries=1)
    scenario = Scenario(name="filtered").interact(
        inputs=llm_gen, outputs=lambda inputs: inputs
    )

    result = await scenario.run(return_exception=False)

    assert result.errored
    assert gen._calls == 2
    error = result.steps[0].error
    assert error is not None
    assert error.exception_type == "InputGenerationRefused"
