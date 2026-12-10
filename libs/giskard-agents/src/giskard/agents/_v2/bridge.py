"""One-way legacy -> new ``Chat`` conversion; the only code aware of both message shapes."""

import json
from typing import Any, cast

from any_llm.types.completion import (
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    Function,
    Reasoning,
)
from giskard.llm import types as legacy

from ..chat import Chat as LegacyChat
from .chat import Chat, ContentPart, InputMessage, Message


def _content(content: Any) -> str | list[ContentPart]:
    if isinstance(content, str):
        return content
    return [ContentPart(type=p.type, text=p.text) for p in content]


def _message(m: legacy.ChatMessage) -> Message:
    if isinstance(m, legacy.AssistantMessage):
        content, refusal = m.content, m.refusal
        if content is not None and not isinstance(content, str):
            texts = [p.text for p in content if isinstance(p, legacy.TextContent)]
            refusals = [
                p.refusal for p in content if isinstance(p, legacy.RefusalContent)
            ]
            content = "".join(texts) if texts else None
            refusal = refusal or "".join(refusals) or None
        return ChatCompletionMessage(
            role="assistant",
            content=content,
            refusal=refusal,
            # Kept for display only; to_wire never sends it back.
            reasoning=Reasoning(content=m.reasoning) if m.reasoning else None,
            tool_calls=cast(
                Any,
                [
                    ChatCompletionMessageFunctionToolCall(
                        type="function",
                        id=tc.id,
                        function=Function(
                            name=tc.function.name,
                            arguments=tc.function.arguments
                            if isinstance(tc.function.arguments, str)
                            else json.dumps(tc.function.arguments),
                        ),
                    )
                    for tc in m.tool_calls
                ],
            )
            if m.tool_calls
            else None,
        )
    if isinstance(m, legacy.FunctionMessage):
        raise ValueError(
            "Legacy FunctionMessage (deprecated) has no new-path equivalent"
        )
    return InputMessage(
        role=m.role,
        content=_content(m.content),
        tool_call_id=m.tool_call_id if isinstance(m, legacy.ToolMessage) else None,
    )


def from_legacy(chat: LegacyChat[Any]) -> Chat[Any]:
    """Convert a legacy ``Chat`` into a new-path ``Chat``.

    Lossy only for ``thought_signature`` (Gemini replay bytes on text parts / tool
    calls): legacy excludes it from serialization and the new path has no automatic
    mapping, so it is dropped. Legacy messages carry no usage, so none is mapped.
    """
    return Chat[Any](
        messages=[_message(m) for m in chat.messages],
        output_model=chat.output_model,
        context=chat.context,
        error=chat.error,
    )
