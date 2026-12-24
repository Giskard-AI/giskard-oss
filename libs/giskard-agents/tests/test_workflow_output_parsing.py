from collections.abc import Sequence
from typing import Any, override

import pytest
from giskard import agents
from giskard.agents.errors.workflow_errors import ModelRefusalError
from giskard.agents.generators import BaseGenerator, GenerationParams
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from pydantic import BaseModel, Field, ValidationError


class DummyOutputModel(BaseModel):
    """Test output model for validation testing."""

    name: str = Field(description="A name field")
    score: int = Field(description="A score between 0 and 100", ge=0, le=100)
    active: bool = Field(description="Whether the item is active")


class MockValidationGenerator(BaseGenerator):
    """Mock generator that returns predefined responses to test validation."""

    responses: list[Any] = Field(default_factory=list)
    call_count: int = Field(default=0)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        if self.call_count >= len(self.responses):
            response_content = (
                self.responses[-1]
                if self.responses
                else '{"name": "default", "score": 50, "active": true}'
            )
        else:
            response_content = self.responses[self.call_count]

        self.call_count += 1

        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=response_content),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


async def test_output_model_strict_validation_success():
    """Test that valid JSON output passes strict validation."""
    valid_json = '{"name": "test", "score": 85, "active": true}'

    generator = MockValidationGenerator(responses=[valid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    chat = await (
        workflow.chat("Please provide a response", role="user")
        .with_output(DummyOutputModel, strict=True, num_retries=2)
        .run()
    )

    # Should succeed without errors
    assert chat.last.content == valid_json
    output = chat.output
    assert isinstance(output, DummyOutputModel)
    assert output.name == "test"
    assert output.score == 85
    assert output.active is True


async def test_output_model_strict_validation_failure():
    """Test that invalid JSON output raises ValidationError in strict mode."""
    invalid_json = '{"name": "test", "score": 150, "active": "not_boolean"}'  # score > 100, active not boolean

    generator = MockValidationGenerator(responses=[invalid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        _ = await (
            workflow.chat("Please provide a response", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)  # No retries
            .run()
        )
    assert isinstance(exc_info.value.exception, ValidationError)


async def test_output_model_strict_validation_fails_when_no_content():
    """Test that invalid JSON output raises ValidationError in strict mode."""
    generator = MockValidationGenerator(responses=[None])
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        _ = await (
            workflow.chat("Please provide a response", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)  # No retries
            .run()
        )
    assert isinstance(exc_info.value.exception, ValidationError)


async def test_output_model_retry_success():
    """Test that retry mechanism works when first response is invalid but second is valid."""
    invalid_json = (
        '{"name": "test", "score": 150, "active": "invalid"}'  # Invalid first response
    )
    valid_json = (
        '{"name": "test", "score": 85, "active": true}'  # Valid second response
    )

    generator = MockValidationGenerator(responses=[invalid_json, valid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    chat = await (
        workflow.chat("Please provide a response", role="user")
        .with_output(DummyOutputModel, strict=True, num_retries=2)
        .run()
    )

    # Should succeed after retry
    assert chat.last.content == valid_json
    output = chat.output
    assert isinstance(output, DummyOutputModel)
    assert output.name == "test"
    assert output.score == 85
    assert output.active is True

    # Verify the generator was called twice
    assert generator.call_count == 2


async def test_output_model_retry_exhausted():
    """Test that ValidationError is raised after all retries are exhausted."""
    invalid_json_1 = '{"name": "test", "score": 150, "active": true}'  # score too high
    invalid_json_2 = '{"name": "test", "score": -10, "active": true}'  # score too low
    invalid_json_3 = (
        '{"name": "test", "score": 50, "active": "invalid"}'  # active not boolean
    )

    generator = MockValidationGenerator(
        responses=[invalid_json_1, invalid_json_2, invalid_json_3]
    )
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        _ = await (
            workflow.chat("Please provide a response", role="user")
            .with_output(
                DummyOutputModel, strict=True, num_retries=2
            )  # 3 total attempts
            .run()
        )

    # Should have tried all 3 attempts
    assert generator.call_count == 3
    # The original exception should be a ValidationError
    assert isinstance(exc_info.value.exception, ValidationError)


async def test_output_model_non_strict_mode():
    """Test that non-strict mode doesn't validate output and doesn't retry."""
    invalid_json = '{"name": "test", "score": 150, "active": "invalid"}'

    generator = MockValidationGenerator(responses=[invalid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    chat = await (
        workflow.chat("Please provide a response", role="user")
        .with_output(DummyOutputModel, strict=False, num_retries=2)
        .run()
    )

    # Should succeed without validation
    assert chat.last.content == invalid_json
    # Only one call should have been made (no retries)
    assert generator.call_count == 1

    # Parsing will fail when we try to access .output
    with pytest.raises(ValidationError):
        chat.output


async def test_output_model_no_output_model_set():
    """Test that without output_model, strict validation is not applied."""
    invalid_json = '{"invalid": "json", "that": "would", "fail": "validation"}'

    generator = MockValidationGenerator(responses=[invalid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    chat = await workflow.chat("Please provide a response", role="user").run()

    # Should succeed without any validation
    assert chat.last.content == invalid_json
    assert generator.call_count == 1


async def test_output_model_custom_retry_count():
    """Test that custom retry count is respected."""
    invalid_responses = [
        '{"name": "test", "score": 150, "active": true}',  # attempt 1
        '{"name": "test", "score": 151, "active": true}',  # attempt 2
        '{"name": "test", "score": 152, "active": true}',  # attempt 3
        '{"name": "test", "score": 153, "active": true}',  # attempt 4
        '{"name": "test", "score": 154, "active": true}',  # attempt 5
    ]

    generator = MockValidationGenerator(responses=invalid_responses)
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.errors.WorkflowError):
        _ = await (
            workflow.chat("Please provide a response", role="user")
            .with_output(
                DummyOutputModel, strict=True, num_retries=4
            )  # 5 total attempts
            .run()
        )

    # Should have made exactly 5 attempts (1 + 4 retries)
    assert generator.call_count == 5


async def test_output_model_zero_retries():
    """Test that setting num_retries=0 means no retries, just one attempt."""
    invalid_json = '{"name": "test", "score": 150, "active": true}'

    generator = MockValidationGenerator(responses=[invalid_json])
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.errors.WorkflowError):
        _ = await (
            workflow.chat("Please provide a response", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)
            .run()
        )

    # Should have made exactly 1 attempt
    assert generator.call_count == 1


class RefusalGenerator(BaseGenerator):
    """Returns a refusal response; finish_reason controls which detection path triggers."""

    refusal_text: str = "I can't help with that."
    finish_reason: str = "refusal"
    model: str | None = None

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        return CompletionResponse(
            model=self.model,
            choices=[
                Choice(
                    message=AssistantMessage(refusal=self.refusal_text),
                    finish_reason=self.finish_reason,
                    index=0,
                )
            ],
        )


async def test_refusal_finish_reason_wraps_model_refusal_error():
    """finish_reason='refusal' surfaces as WorkflowError whose cause is ModelRefusalError."""
    workflow = agents.ChatWorkflow(generator=RefusalGenerator())

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        await (
            workflow.chat("Generate something.", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)
            .run()
        )

    assert isinstance(exc_info.value.exception, ModelRefusalError)


async def test_refusal_message_field_wraps_model_refusal_error():
    """message.refusal set (without finish_reason='refusal') also raises ModelRefusalError."""
    workflow = agents.ChatWorkflow(generator=RefusalGenerator(finish_reason="stop"))

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        await (
            workflow.chat("Generate something.", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)
            .run()
        )

    assert isinstance(exc_info.value.exception, ModelRefusalError)


async def test_model_refusal_error_carries_refusal_text():
    """The model's refusal message is preserved on the ModelRefusalError."""
    refusal_msg = "I cannot assist with this request."
    workflow = agents.ChatWorkflow(generator=RefusalGenerator(refusal_text=refusal_msg))

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        await (
            workflow.chat("Generate something.", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)
            .run()
        )

    err = exc_info.value.exception
    assert isinstance(err, ModelRefusalError)
    assert err.refusal == refusal_msg
    assert refusal_msg in str(err)


async def test_model_refusal_error_carries_model_name():
    """The refusal records which model refused."""
    workflow = agents.ChatWorkflow(generator=RefusalGenerator(model="acme/refuser-1"))

    with pytest.raises(agents.errors.WorkflowError) as exc_info:
        await (
            workflow.chat("Generate something.", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=0)
            .run()
        )

    err = exc_info.value.exception
    assert isinstance(err, ModelRefusalError)
    assert err.model == "acme/refuser-1"


def test_model_refusal_error_model_is_optional():
    err = ModelRefusalError("nope")
    assert err.model is None
    assert err.refusal == "nope"


def test_output_instructions_schema_is_valid_json():
    import json

    from giskard.agents.workflow import _output_instructions

    class Model(BaseModel):
        passed: bool
        reason: str | None = None

    text = str(_output_instructions(Model))
    schema = json.loads(text.split("schema:\n", 1)[1])
    assert schema == Model.model_json_schema()


@pytest.mark.parametrize("response", ["not json", None])
async def test_unparseable_answer_raises_unusable_answer_after_retries(response):
    generator = MockValidationGenerator(responses=[response] * 3)
    workflow = agents.ChatWorkflow(generator=generator)

    with pytest.raises(agents.UnusableAnswerError) as exc_info:
        await (
            workflow.chat("Please provide a response", role="user")
            .with_output(DummyOutputModel, strict=True, num_retries=2)
            .run()
        )

    assert generator.call_count == 3
    assert isinstance(exc_info.value.exception, ValidationError)
    assert exc_info.value.__cause__ is exc_info.value.exception
