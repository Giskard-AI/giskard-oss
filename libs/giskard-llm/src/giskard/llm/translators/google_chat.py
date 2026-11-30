import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Required, TypedDict, cast

from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    field_serializer,
    model_validator,
)

from ..types import (
    AssistantMessage,
    ChatMessage,
    Choice,
    CompletionContent,
    CompletionResponse,
    FunctionMessage,
    RefusalContent,
    TextContent,
    ToolCall,
    ToolCallFunction,
    ToolDef,
    ToolMessage,
    Usage,
    UserMessage,
)
from ..types._base import _BaseModel

if TYPE_CHECKING:
    from google.genai.types import (
        ContentListUnionDict,
        ContentUnionDict,
        GenerateContentConfigDict,
        GenerateContentResponse,
        Part,
        PartDict,
        ToolDict,
    )

    class GenerateContentParams(TypedDict, total=False):
        model: Required[str]
        contents: Required[ContentListUnionDict]
        config: GenerateContentConfigDict


_PROVIDER = "google/chat"
PROVIDER = "google"

KNOWN_COMPLETION_PARAMS = frozenset(
    {"temperature", "max_tokens", "tools", "response_format", "safety_settings"}
)

# Sentinel that skips Gemini 3 thought-signature validation when we have no real
# signature for a tool call. https://ai.google.dev/gemini-api/docs/thought-signatures
_SKIP_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"

logger = logging.getLogger(__name__)


@ToolDef.register_serializer(_PROVIDER)
def serialize_tool_def(tool: ToolDef, _info: SerializationInfo) -> "ToolDict":
    return {
        "function_declarations": [
            {
                "name": tool.function.name,
                "description": tool.function.description or "No description provided",
                "parameters": tool.function.parameters,  # pyright: ignore[reportReturnType]
            }
        ]
    }


def _text_content(text: str) -> "PartDict":
    return {"text": text}


def _replayable_thought_signature(
    signature: bytes | None,
    sig_provider: str | None,
    info: SerializationInfo,
) -> bytes | None:
    if signature is None:
        return None
    target_provider = (
        info.context.get("thought_signature_provider", PROVIDER)
        if isinstance(info.context, dict)
        else PROVIDER
    )
    if sig_provider is not None and sig_provider != target_provider:
        return None
    return signature


@TextContent.register_serializer(_PROVIDER)
def serialize_text_content(
    content: TextContent, _info: SerializationInfo
) -> "PartDict":
    part = _text_content(content.text)
    signature = _replayable_thought_signature(
        content.thought_signature, content.thought_signature_provider, _info
    )
    if signature is not None:
        part["thought_signature"] = signature
    return part


@RefusalContent.register_serializer(_PROVIDER)
def serialize_refusal_content(
    content: RefusalContent, _info: SerializationInfo
) -> "PartDict":
    return _text_content(content.refusal)


def _assistant_content_to_parts(
    content: str | Sequence[CompletionContent], info: SerializationInfo
) -> "Sequence[PartDict]":
    if isinstance(content, str):
        return [_text_content(content)]
    return [
        cast("PartDict", cast(object, c.model_dump(context=info.context)))
        for c in content
    ]


@ToolCall.register_serializer(_PROVIDER)
def serialize_tool_call(tool_call: ToolCall, info: SerializationInfo) -> "PartDict":
    signature = _replayable_thought_signature(
        tool_call.thought_signature, tool_call.thought_signature_provider, info
    )
    return {
        "function_call": {
            "name": tool_call.function.name,
            "args": tool_call.function.arguments,
        },
        "thought_signature": signature or _SKIP_THOUGHT_SIGNATURE,
    }


@UserMessage.register_serializer(_PROVIDER)
def serialize_user_message(
    message: UserMessage, info: SerializationInfo
) -> "ContentUnionDict":
    if isinstance(message.content, str):
        return {
            "role": "user",
            "parts": [_text_content(message.content)],
        }
    else:
        return {
            "role": "user",
            "parts": [
                cast("PartDict", cast(object, c.model_dump(context=info.context)))
                for c in message.content
            ],
        }


def _get_name_from_call_id(call_id: str, info: SerializationInfo) -> str | None:
    if not isinstance(info.context, dict):
        return None

    call_ids_to_name = info.context.get("tool_call_id_to_name", {})

    if call_id in call_ids_to_name:
        return call_ids_to_name[call_id]
    return None


@ToolMessage.register_serializer(_PROVIDER)
def serialize_tool_message(
    message: ToolMessage, info: SerializationInfo
) -> "ContentUnionDict":
    name = _get_name_from_call_id(message.tool_call_id, info)
    if name is None:
        raise ValueError(f"Tool call id {message.tool_call_id} not found in context")

    return {
        "role": "user",
        "parts": [
            {
                "function_response": {
                    "name": name,
                    "response": {"result": message.content},
                }
            }
        ],
    }


@FunctionMessage.register_serializer(_PROVIDER)
def serialize_function_message(
    message: FunctionMessage, info: SerializationInfo
) -> "ContentUnionDict":
    raise ValueError(f"Unsupported message role for google chat: {message.role}")


@AssistantMessage.register_serializer(_PROVIDER)
def serialize_assistant_message(
    message: AssistantMessage, info: SerializationInfo
) -> "ContentUnionDict":
    parts = []
    if message.content is not None:
        parts.extend(_assistant_content_to_parts(message.content, info))
    if message.refusal is not None:
        parts.append(_text_content(message.refusal))
    if message.tool_calls is not None:
        parts.extend(
            [
                cast("PartDict", cast(object, tc.model_dump(context=info.context)))
                for tc in message.tool_calls
            ]
        )
    return {
        "role": "model",
        "parts": parts,
    }


def _extract_system_instruction(messages: Sequence[ChatMessage]) -> list[str] | None:
    system_parts = [
        m.text
        for m in messages
        if (m.role == "system" or m.role == "developer") and m.text is not None
    ]
    return system_parts if system_parts else None


class GoogleChatConfigParams(_BaseModel):
    tools: Sequence[ToolDef] | None
    system_instruction: str | list[str] | None = None
    temperature: float | None = None
    max_output_tokens: int | None = Field(default=None, validation_alias="max_tokens")
    response_mime_type: Literal["application/json"] | None = None
    response_schema: type[BaseModel] | None = None


class GoogleChatParams(_BaseModel):
    model: str
    contents: Sequence[ChatMessage]
    config: GoogleChatConfigParams

    @field_serializer("contents")
    def serialize_messages(
        self, value: Sequence[ChatMessage], info: SerializationInfo
    ) -> Any:
        tool_call_id_to_name: dict[str, str] = {}
        for m in value:
            if isinstance(m, AssistantMessage):
                for tc in m.tool_calls or []:
                    tool_call_id_to_name[tc.id] = tc.function.name

        if isinstance(info.context, dict):
            context = info.context.copy()
            context["tool_call_id_to_name"] = tool_call_id_to_name
        else:
            context = info.context

        serialized: list[dict[str, Any]] = []
        prev_was_tool = False
        for m in value:
            dumped = m.model_dump(context=context)
            is_tool = isinstance(m, ToolMessage)
            if is_tool and prev_was_tool:
                # Gemini requires all parallel function_response parts in one user Content turn.
                serialized[-1] = {
                    **serialized[-1],
                    "parts": [*serialized[-1]["parts"], *dumped["parts"]],
                }
            else:
                serialized.append(dumped)
            prev_was_tool = is_tool

        return serialized

    @model_validator(mode="before")
    @classmethod
    def _coerce_dict(cls, v: Any) -> Any:
        if not isinstance(v, dict):
            return v

        v = v.copy()

        v["config"] = v.get("config", {})

        # Extract system instruction from messages
        system_instruction = _extract_system_instruction(v["contents"])
        if system_instruction:
            v["config"]["system_instruction"] = system_instruction

        # Remove system and developer messages from messages
        v["contents"] = [
            m for m in v["contents"] if m.role not in ("system", "developer")
        ]

        # Setup response_format for JSON output
        if (
            "response_format" in v["config"]
            and isinstance(v["config"]["response_format"], type)
            and issubclass(v["config"]["response_format"], BaseModel)
        ):
            v["config"]["response_mime_type"] = "application/json"
            v["config"]["response_schema"] = v["config"].pop("response_format")

        return v


REFUSAL_REASONS = frozenset(
    {
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_SAFETY",
        "RECITATION",
        "IMAGE_RECITATION",
    }
)

FINISH_REASON_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
} | {reason: "refusal" for reason in REFUSAL_REASONS}


class GoogleChatTranslator:
    @staticmethod
    def to_google(
        model: str,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolDef] | None = None,
        provider: str = PROVIDER,
        **params: Any,
    ) -> "GenerateContentParams":
        unknown = set(params) - KNOWN_COMPLETION_PARAMS
        if unknown:
            logger.warning(
                "%s provider: ignoring unknown completion params: %s",
                PROVIDER,
                sorted(unknown),
            )

        params_copy = dict(params)
        config_base = dict(params_copy.pop("config", {}))
        google_params = GoogleChatParams.model_validate(
            {
                "model": model,
                "contents": messages,
                "config": {
                    "tools": tools,
                    **config_base,
                    **params_copy,
                },
            }
        )

        return cast(
            "GenerateContentParams",
            cast(
                object,
                google_params.model_dump(
                    context={
                        "provider": _PROVIDER,
                        "thought_signature_provider": provider,
                    }
                ),
            ),
        )

    @staticmethod
    def part_content_to_giskard(
        part: "Part",
        num_messages: int,
        part_index: int,
        *,
        provider: str = PROVIDER,
    ) -> CompletionContent | ToolCall:
        sig_provider = provider if part.thought_signature is not None else None
        # Check function_call before text: gateways/adapters may emit an empty text=""
        # alongside function_call, while standalone text="" (e.g. trailing thought_signature)
        # still falls through to TextContent.
        if part.function_call is not None:
            fc = part.function_call
            return ToolCall(
                id=f"call_{num_messages}_{part_index}",
                type="function",
                function=ToolCallFunction(
                    name=fc.name or "",
                    arguments=fc.args or {},
                ),
                thought_signature=part.thought_signature,
                thought_signature_provider=sig_provider,
            )
        if part.text is not None:
            return TextContent(
                text=part.text,
                thought_signature=part.thought_signature,
                thought_signature_provider=sig_provider,
            )
        raise ValueError(f"Unsupported part content type: {part}")

    @staticmethod
    def parts_to_giskard(
        parts: "Sequence[Part]",
        num_messages: int,
        *,
        provider: str = PROVIDER,
    ) -> tuple[Sequence[CompletionContent], Sequence[ToolCall]]:
        content: list[CompletionContent] = []
        tool_calls: list[ToolCall] = []
        for part_index, part in enumerate(parts):
            converted = GoogleChatTranslator.part_content_to_giskard(
                part, num_messages, part_index, provider=provider
            )
            if isinstance(converted, ToolCall):
                if part.text:
                    content.append(TextContent(text=part.text))
                tool_calls.append(converted)
            else:
                content.append(converted)
        return content, tool_calls

    @staticmethod
    def from_google(
        raw: "GenerateContentResponse",
        model: str,
        num_messages: int,
        *,
        provider: str = PROVIDER,
    ) -> CompletionResponse:
        choices: list[Choice] = []
        if not raw.candidates:
            return CompletionResponse(choices=[], model=model)

        # ``candidate.finish_reason`` is a ``FinishReason`` enum whose ``str()`` is
        # ``"FinishReason.SAFETY"`` (etc.), not the bare ``"SAFETY"`` the map is keyed
        # on -- so read ``.value``. The SDK is an optional dep imported by the caller,
        # so ``FinishReason`` is resolved lazily here (never at module load).
        from google.genai.types import FinishReason

        for i, candidate in enumerate(raw.candidates):
            finish_reason = "stop"

            fr = candidate.finish_reason
            raw_finish_reason = (
                fr.value if isinstance(fr, FinishReason) else str(fr or "")
            )
            if fr:
                finish_reason = FINISH_REASON_MAP.get(raw_finish_reason, "stop")

            refusal_out = (
                (candidate.finish_message or raw_finish_reason)
                if finish_reason == "refusal"
                else None
            )

            if candidate.content and candidate.content.parts:
                content, tool_calls = GoogleChatTranslator.parts_to_giskard(
                    candidate.content.parts,
                    num_messages,
                    provider=provider,
                )
                if tool_calls:
                    finish_reason = "tool_calls"
            else:
                content = None
                tool_calls = None

            choices.append(
                Choice(
                    message=AssistantMessage(
                        role="assistant",
                        content=content if content else None,
                        refusal=refusal_out,
                        tool_calls=tool_calls if tool_calls else None,
                    ),
                    finish_reason=finish_reason,
                    index=i,
                )
            )

        usage = None
        if raw.usage_metadata:
            # google-genai defines total_token_count as the sum of prompt,
            # candidates, tool_use_prompt and thoughts token counts. thoughts_token_count
            # is generated (and billed) output, so fold it into output_tokens; likewise
            # count tool_use_prompt on the input side. This keeps
            # input_tokens + output_tokens == total_tokens when the model thinks.
            um = raw.usage_metadata
            input_tokens = (um.prompt_token_count or 0) + (
                um.tool_use_prompt_token_count or 0
            )
            output_tokens = (um.candidates_token_count or 0) + (
                um.thoughts_token_count or 0
            )
            usage = Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=um.total_token_count or (input_tokens + output_tokens),
            )

        return CompletionResponse(choices=choices, model=model, usage=usage)
