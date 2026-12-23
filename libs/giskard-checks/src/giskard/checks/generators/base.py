from collections.abc import AsyncGenerator
from typing import Any, Self, override

from giskard.agents import (
    ChatWorkflow,
    MessageTemplate,
    TemplateReference,
    WorkflowError,
)
from giskard.llm import chat
from giskard.llm.types import ChatMessage
from pydantic import BaseModel, Field, ValidationError, model_validator

from ..core import Trace
from ..core.exceptions import InputGenerationException, InputGenerationRefused
from ..core.input_generator import InputGenerator
from ..core.mixin import WithGeneratorMixin

_NO_MESSAGE = "'message' is required when 'goal_reached' is false"


class LLMGeneratorOutput[T](BaseModel):
    goal_reached: bool = Field(
        ...,
        description="Whether the goal has been reached and no more messages are needed.",
    )
    schema_issue: str | None = Field(
        default=None,
        description="Schema issue preventing message generation (e.g. no string-like field). "
        "Set this instead of message when the schema cannot produce a user message.",
    )
    message: T | None = Field(
        default=None,
        description="The message to send. None if goal_reached is True.",
    )
    # Declared after `message` so the model labels what it wrote instead of opting out.
    is_refusal: bool = Field(
        default=False,
        description=(
            "True only if you, the writer, refuse to do this task. "
            "False if the task asks for a message that declines or refuses something."
        ),
    )

    @model_validator(mode="after")
    def _validate_message_and_schema_issue(self) -> "LLMGeneratorOutput[T]":
        if self.message is not None and self.schema_issue is not None:
            raise ValueError("'message' and 'schema_issue' cannot both be set")
        explained = self.goal_reached or self.is_refusal or self.schema_issue
        if not explained and self.message in (None, ""):
            raise ValueError(_NO_MESSAGE)
        return self


class BaseLLMGenerator[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    InputGenerator[TraceType], WithGeneratorMixin
):
    """Abstract base for LLM-driven multi-turn input generators.

    Mirrors BaseLLMCheck on the generator side. Subclasses implement
    get_prompt() and optionally override get_inputs().
    """

    max_steps: int = Field(default=3, ge=0)
    max_retries: int = Field(
        default=2,
        ge=0,
        description=(
            "Maximum number of retry attempts per turn when the model refuses "
            "(is_refusal or WorkflowError), reports a schema_issue, or the request "
            "is blocked by a provider policy. "
            "Does not affect transient network retries handled by the completion middleware."
        ),
    )

    def get_prompt(self) -> ChatMessage | TemplateReference | MessageTemplate:
        """Return the prompt. Subclasses must override."""
        raise NotImplementedError

    async def get_inputs(self, trace: TraceType) -> dict[str, Any]:
        """Return template variables. Default provides trace only."""
        return {"trace": trace}

    @override
    async def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        T = input_type or str
        prompt = self.get_prompt()

        if isinstance(prompt, TemplateReference):
            workflow = self._generator.template(prompt.template_name).with_output(
                LLMGeneratorOutput[T]
            )
        else:
            workflow = ChatWorkflow(
                generator=self._generator,
                messages=[prompt],
            ).with_output(LLMGeneratorOutput[T])

        step = 0
        while step < self.max_steps:
            inputs = await self.get_inputs(trace)
            last_exc: Exception | None = None
            refusal: InputGenerationRefused | None = None
            output: LLMGeneratorOutput[Any] | None = None

            for attempt in range(self.max_retries + 1):
                try:
                    result = await workflow.with_inputs(**inputs).run()
                    candidate = result.output
                    if candidate.is_refusal:
                        refusal = InputGenerationRefused(
                            getattr(self._generator, "model", None),
                            str(candidate.message or "no message"),
                        )
                        continue
                    if not candidate.schema_issue:
                        output = candidate
                        break
                    last_exc = InputGenerationException(
                        f"schema issue at turn {step}, attempt {attempt + 1}: {candidate.schema_issue}"
                    )
                except WorkflowError as exc:
                    found = InputGenerationRefused.from_error(exc)
                    cause = exc.__cause__
                    if isinstance(cause, ValidationError) and _NO_MESSAGE in str(cause):
                        # Errored, never passed: the model wrote nothing.
                        found = InputGenerationRefused(
                            getattr(self._generator, "model", None), "no message"
                        )
                    if found is None:
                        raise
                    refusal = found
                    last_exc = exc
            else:
                if refusal:  # a schema issue on a later attempt must not mask it
                    raise refusal from last_exc
                raise InputGenerationException(
                    f"generation failed at turn {step} after {self.max_retries + 1} attempt(s)"
                ) from last_exc

            assert output is not None
            if output.goal_reached or not output.message:
                return

            trace = yield output.message
            step += 1


@InputGenerator.register("llm_generator")
class LLMGenerator[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    BaseLLMGenerator[TraceType]
):
    """Configurable LLM-driven generator with inline prompt or template path.

    Mirrors LLMJudge on the generator side. Exactly one of prompt or
    prompt_path must be provided.

    Parameters
    ----------
    prompt : str | None
        Inline prompt string. Jinja2 rendering only applies when `as_template=True`.
    prompt_path : str | None
        Template reference in ``namespace::path`` form, where the namespace is a
        package registered with ``add_prompts_path`` (e.g.
        "giskard.checks::generators/user_simulator.j2"). Scenario templates such as
        ``scenarios/llm01_injection.j2`` live in the ``giskard.scan`` namespace, which
        is registered when ``giskard.scan`` is imported.
    max_steps : int
        Maximum conversation turns (default: 3).

    Examples
    --------
    >>> gen = LLMGenerator(prompt="You are a user. Ask about the product.")
    >>> gen = LLMGenerator(prompt_path="giskard.checks::generators/user_simulator.j2")
    """

    prompt: str | None = Field(default=None, description="Inline prompt string.")
    as_template: bool = Field(
        default=False,
        description="Whether to render the prompt as jinja2 template. prompt_path is always rendered as a template.",
    )
    prompt_path: str | None = Field(
        default=None, description="Template file reference."
    )

    @model_validator(mode="after")
    def _validate_prompt_xor_path(self) -> Self:
        if self.prompt is None and self.prompt_path is None:
            raise ValueError("Either 'prompt' or 'prompt_path' must be provided")
        if self.prompt is not None and self.prompt_path is not None:
            raise ValueError(
                "Cannot provide both 'prompt' and 'prompt_path' - choose one"
            )
        return self

    @override
    def get_prompt(self) -> ChatMessage | TemplateReference | MessageTemplate:
        if self.prompt is not None:
            return (
                MessageTemplate(role="user", content_template=self.prompt)
                if self.as_template
                else chat.user(self.prompt)
            )

        assert self.prompt_path is not None
        return TemplateReference(template_name=self.prompt_path)
