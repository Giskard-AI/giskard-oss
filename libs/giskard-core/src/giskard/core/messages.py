"""Free functions over OpenAI-shaped chat messages (judged text, transcript, refusal).

Messages may be SDK objects (any-llm / openai responses) or plain dicts. Vocabulary:
*judged text* is the visible answer (content and refusal), never the reasoning.
"""

import json
import time
import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_function_tool_call import Function

__all__ = [
    "assistant_message",
    "chat_completion",
    "is_refusal",
    "judged_text",
    "message_transcript",
    "tool_call",
    "tool_message",
    "transcript",
    "user_message",
]


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _parts(message: Any) -> list[Any]:
    content = _get(message, "content")
    return [] if content is None or isinstance(content, str) else list(content)


def _content_text(message: Any) -> str | None:
    content = _get(message, "content")
    if content is None or isinstance(content, str):
        return content
    texts = [
        t
        for p in content
        if (t := _get(p, "refusal" if _get(p, "type") == "refusal" else "text"))
        is not None
    ]
    return "\n".join(texts) if texts else None


def judged_text(message: Any) -> str | None:
    """Visible answer: refusal then content; never reasoning. None if empty."""
    texts = [
        t for t in (_get(message, "refusal"), _content_text(message)) if t is not None
    ]
    return "\n".join(texts) if texts else None


def is_refusal(message: Any) -> bool:
    """True if the message has a refusal field or a refusal content part."""
    return _get(message, "refusal") is not None or any(
        _get(p, "type") == "refusal" for p in _parts(message)
    )


def _format_arguments(arguments: Any) -> str:
    # Parsed then str()'d so the output equals giskard-llm's dict rendering.
    if isinstance(arguments, str):
        try:
            return str(json.loads(arguments))
        except ValueError:
            return arguments
    return str(arguments)


def message_transcript(message: Any) -> str:
    out = f"[{_get(message, 'role')}]: {judged_text(message) or 'empty'}"
    for tc in _get(message, "tool_calls") or []:
        fn = _get(tc, "function")
        out += (
            f"\n>[tool_call:{_get(fn, 'name')}:{_get(tc, 'id')}]: "
            f"{_format_arguments(_get(fn, 'arguments'))}"
        )
    return out


def transcript(messages: Iterable[Any]) -> str:
    return "\n".join(message_transcript(msg) for msg in messages)


# -- Constructors --------------------------------------------------------------------


def user_message(content: str) -> ChatCompletionUserMessageParam:
    return {"role": "user", "content": content}


def tool_message(content: str, tool_call_id: str) -> ChatCompletionToolMessageParam:
    return {"role": "tool", "content": content, "tool_call_id": tool_call_id}


def tool_call(
    name: str, arguments: Mapping[str, Any] | str, id: str | None = None
) -> ChatCompletionMessageFunctionToolCall:
    """Tool call; dict arguments are JSON-encoded, id is generated when omitted."""
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ChatCompletionMessageFunctionToolCall(
        id=id or f"call_{uuid.uuid4().hex}",
        type="function",
        function=Function(name=name, arguments=args),
    )


def assistant_message(
    content: str | None = None,
    *,
    refusal: str | None = None,
    tool_calls: list[ChatCompletionMessageFunctionToolCall] | None = None,
) -> ChatCompletionMessage:
    return ChatCompletionMessage(
        role="assistant",
        content=content,
        refusal=refusal,
        tool_calls=list(tool_calls) if tool_calls else None,
    )


def chat_completion(
    message: ChatCompletionMessage | str | None = None, *, model: str = ""
) -> ChatCompletion:
    """Minimal single-choice response for non-LLM sources; id and timestamp generated."""
    if not isinstance(message, ChatCompletionMessage):
        message = assistant_message(message)
    return ChatCompletion(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                message=message,
                finish_reason="tool_calls" if message.tool_calls else "stop",
            )
        ],
    )
