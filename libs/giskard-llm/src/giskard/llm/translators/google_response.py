import logging
from collections.abc import Iterable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Required, TypedDict, cast

from giskard.llm.types._base import _BaseModel
from pydantic import BaseModel, SerializationInfo, field_serializer, model_validator

from ..types import (
    ResponseEasyInputMessage,
    ResponseFunctionCallOutput,
    ResponseFunctionToolCall,
    ResponseInputItem,
    ResponseInputText,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseReasoningItem,
    ResponseReasoningSummary,
    ResponseResult,
    ToolDef,
    Usage,
)
from ..utils import deserialize_arguments
from ._unsupported import handle_unsupported_content

if TYPE_CHECKING:
    # Type-checking follows the locked SDK (google-genai 3.x: ``_gaos``). The same
    # names live in ``google.genai._interactions.types`` on 2.x; these imports are
    # never executed, so runtime stays compatible with both.
    from google.genai._gaos.types.interactions import (
        ContentParam,
        GenerationConfigParam,
        Interaction,
        InteractionsInputParam,
        ModelOutputStepParam,
        StepParam,
        TextContentParam,
        ThoughtStepParam,
        ToolParam,
        UserInputStepParam,
    )
    from httpx import Timeout as httpxTimeout

    class InteractionCreateParams(TypedDict, total=False):
        input: Required[InteractionsInputParam]
        model: Required[str]
        previous_interaction_id: str
        system_instruction: str
        timeout: float | httpxTimeout
        tools: Iterable[ToolParam]
        generation_config: GenerationConfigParam
        response_format: object
        response_mime_type: str
else:
    # Skip validation for httpxTimeout
    httpxTimeout = Any

_PROVIDER = "google/response"
PROVIDER = "google"
# Provenance tag on ResponseReasoningItem.format; keeps other providers from replaying it.
_REASONING_FORMAT = "google-interactions-v1"
KNOWN_RESPONSE_PARAMS = frozenset({"temperature", "timeout", "response_format"})


logger = logging.getLogger(__name__)


@ToolDef.register_serializer(_PROVIDER)
def serialize_tool_def(tool: ToolDef, _info: SerializationInfo) -> "ToolParam":
    return {
        "type": "function",
        "name": tool.function.name,
        "description": tool.function.description or "No description provided",
        "parameters": tool.function.parameters or {},
    }


def _text_content(text: str) -> "TextContentParam":
    return {"type": "text", "text": text}


def _message_step(
    role: Literal["user", "assistant"],
    content: Iterable["TextContentParam"],
) -> "UserInputStepParam | ModelOutputStepParam":
    # google-genai 3 types step content as a list; 2.x accepted any iterable.
    parts: list["ContentParam"] = list(content)
    if role == "user":
        return {"content": parts, "type": "user_input"}
    return {"content": parts, "type": "model_output"}


@ResponseInputText.register_serializer(_PROVIDER)
def serialize_input_text(
    model: ResponseInputText, _info: SerializationInfo
) -> "TextContentParam":
    return _text_content(model.text)


@ResponseOutputText.register_serializer(_PROVIDER)
def serialize_output_text(
    model: ResponseOutputText, _info: SerializationInfo
) -> "TextContentParam":
    return _text_content(model.text)


@ResponseOutputRefusal.register_serializer(_PROVIDER)
def serialize_output_refusal(
    model: ResponseOutputRefusal, _info: SerializationInfo
) -> "TextContentParam":
    return _text_content(model.refusal)


@ResponseEasyInputMessage.register_serializer(_PROVIDER)
def serialize_easy_input_message(
    model: ResponseEasyInputMessage, info: SerializationInfo
) -> "StepParam | None":
    if model.role == "developer" or model.role == "system":
        return None

    if isinstance(model.content, str):
        return _message_step(model.role, [_text_content(model.content)])

    content = [
        cast("TextContentParam", cast(object, item.model_dump(context=info.context)))
        for item in model.content
    ]
    return _message_step(model.role, content)


@ResponseOutputMessage.register_serializer(_PROVIDER)
def serialize_output_message(
    model: ResponseOutputMessage, info: SerializationInfo
) -> "StepParam":
    if isinstance(model.content, str):
        return _message_step(model.role, [_text_content(model.content)])

    content = [
        cast("TextContentParam", cast(object, item.model_dump(context=info.context)))
        for item in model.content
    ]
    return _message_step(model.role, content)


@ResponseFunctionToolCall.register_serializer(_PROVIDER)
def serialize_output_function_call(
    model: ResponseFunctionToolCall, _info: SerializationInfo
) -> "StepParam":
    return {
        "type": "function_call",
        "id": model.call_id,
        "name": model.name,
        "arguments": deserialize_arguments(model.arguments),
    }


@ResponseFunctionCallOutput.register_serializer(_PROVIDER)
def serialize_output_function_call_output(
    model: ResponseFunctionCallOutput, _info: SerializationInfo
) -> "StepParam":
    if model.name is None:
        # We cannot compute name from call_id alone since function calls are not guaranteed to be in the input.
        raise ValueError("name is required for function calls")

    return {
        "type": "function_result",
        "call_id": model.call_id,
        "name": model.name,
        "result": model.output,
    }


@ResponseReasoningItem.register_serializer(_PROVIDER)
def serialize_reasoning_item(
    model: ResponseReasoningItem, _info: SerializationInfo
) -> "ThoughtStepParam":
    # Thought steps only carry a summary: fall back to raw reasoning text when a
    # (non-Gemini) item has no summary, rather than dropping it.
    texts = [part.text for part in model.summary] or [
        part.text for part in model.content or []
    ]
    step: ThoughtStepParam = {"type": "thought"}
    if texts:
        step["summary"] = [_text_content(text) for text in texts]
    if model.encrypted_content is not None:
        step["signature"] = model.encrypted_content
    return step


# Gemini 3 rejects a replayed ``function_call`` that carries no thought signature
# (400 "Request contains an invalid argument"). The Interactions ``function_call``
# step has no signature field: the signature lives on the ``thought`` step before
# it. When no signed thought is replayed (history from another provider, or the
# thought dropped) a ``thought`` step holding this documented sentinel makes the API
# skip validation. https://ai.google.dev/gemini-api/docs/thought-signatures
_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


def _with_skip_thought_signatures(steps: list[Any]) -> list[Any]:
    """Put a sentinel ``thought`` step before each function call run lacking one.

    Parallel calls share one signature (the thought before the first call of the
    run); every sequential round needs its own.
    """
    out: list[Any] = []
    for step in steps:
        if step.get("type") == "function_call" and (
            not out or out[-1].get("type") not in ("thought", "function_call")
        ):
            out.append({"type": "thought", "signature": _SKIP_THOUGHT_SIGNATURE})
        out.append(step)
    return out


def _extract_system_instruction(input: str | Sequence[ResponseInputItem]) -> str | None:
    if isinstance(input, str):
        return None

    system_parts = [
        part.text
        for part in input
        if (part.type is None or part.type == "message")
        and part.role in ("system", "developer")
    ]
    system_parts = [part for part in system_parts if part is not None]

    return "\n".join(system_parts) if system_parts else None


class GoogleResponseGenerationConfigParam(_BaseModel):
    temperature: float | None = None


class GoogleResponseParams(_BaseModel):
    model: str
    input: str | Sequence[ResponseInputItem]
    system_instruction: str | None = None
    previous_interaction_id: str | None = None
    tools: Sequence[ToolDef] | None
    generation_config: GoogleResponseGenerationConfigParam | None = None
    timeout: float | httpxTimeout | None = None
    response_mime_type: Literal["application/json"] | None = None
    response_format: type[BaseModel] | dict[str, Any] | None = None

    @field_serializer("input")
    def serialize_input(
        self, value: str | Sequence[ResponseInputItem], info: SerializationInfo
    ) -> Any:
        if isinstance(value, str):
            return value

        inputs = [item.model_dump(context=info.context) for item in value]
        return _with_skip_thought_signatures(
            [item for item in inputs if item is not None]
        )

    @model_validator(mode="before")
    @classmethod
    def _coerce_dict(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v

        v = v.copy()

        # Extract system instruction from input and merge with instructions
        instructions_parts = [
            v.get("system_instruction"),
            _extract_system_instruction(v["input"]),
        ]
        instructions_parts = [part for part in instructions_parts if part is not None]
        if instructions_parts:
            v["system_instruction"] = "\n".join(instructions_parts)

        # Move temperature to generation_config
        if "temperature" in v:
            v["generation_config"] = {"temperature": v.pop("temperature")}

        # Setup response_format for JSON output
        if (
            "response_format" in v
            and isinstance(v["response_format"], type)
            and issubclass(v["response_format"], BaseModel)
        ):
            v["response_mime_type"] = "application/json"
            v["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": v["response_format"].model_json_schema(),
            }

        return v


class GoogleResponseTranslator:
    @staticmethod
    def to_google(
        model: str,
        input: str | Sequence[ResponseInputItem],
        *,
        instructions: str | None = None,
        previous_id: str | None = None,
        tools: Sequence[ToolDef] | None = None,
        **params: Any,
    ) -> "InteractionCreateParams":
        unknown = set(params) - KNOWN_RESPONSE_PARAMS
        if unknown:
            logger.warning(
                "%s provider: ignoring unknown response params: %s",
                PROVIDER,
                sorted(unknown),
            )

        google_params = GoogleResponseParams.model_validate(
            {
                "model": model,
                "input": input,
                "system_instruction": instructions,
                "previous_interaction_id": previous_id,
                "tools": tools,
                **params,
            }
        )

        return cast(
            "InteractionCreateParams",
            cast(
                object,
                google_params.model_dump(context={"provider": _PROVIDER}),
            ),
        )

    @staticmethod
    def from_google(
        raw: "Interaction", model: str, *, ignore_unsupported_content: bool = False
    ) -> ResponseResult:
        unsupported = partial(
            handle_unsupported_content,
            PROVIDER,
            ignore_unsupported_content=ignore_unsupported_content,
        )
        outputs: list[ResponseOutputItem] = []
        for step_index, item in enumerate(raw.steps or []):
            if item.type == "model_output":
                for content in item.content or []:
                    if content.type == "text":
                        outputs.append(
                            ResponseOutputMessage(
                                content=[ResponseOutputText(text=content.text)],
                                role="assistant",
                            )
                        )
                    else:
                        unsupported(f"model_output:{content.type}")
            elif item.type == "function_call":
                outputs.append(
                    ResponseFunctionToolCall(
                        call_id=item.id,
                        name=item.name,
                        arguments=item.arguments,
                    )
                )
            elif item.type == "thought":
                summary: list[ResponseReasoningSummary] = []
                for content in item.summary or []:
                    if content.type == "text":
                        summary.append(ResponseReasoningSummary(text=content.text))
                    else:
                        unsupported(f"thought:{content.type}")
                outputs.append(
                    ResponseReasoningItem(
                        # Thought steps have no id; derive a stable one.
                        id=f"thought_{raw.id}_{step_index}",
                        summary=summary,
                        encrypted_content=item.signature,
                        format=_REASONING_FORMAT,
                    )
                )
            else:
                unsupported(item.type)

        usage = None
        if raw.usage:
            usage = Usage(
                input_tokens=raw.usage.total_input_tokens or 0,
                output_tokens=raw.usage.total_output_tokens or 0,
                total_tokens=raw.usage.total_tokens or 0,
            )

        return ResponseResult(
            # Interaction.id is optional on google-genai 3; ResponseResult.id is str.
            id=raw.id or "",
            outputs=outputs,
            model=model,
            usage=usage,
        )
