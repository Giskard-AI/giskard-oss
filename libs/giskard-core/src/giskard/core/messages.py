"""Path-agnostic helpers over chat messages (judged text, transcript, refusal).

Structurally typed on purpose: giskard-core cannot import ``giskard.llm`` (it
depends on us), and the new any-llm path reuses these over its own message types.
"""

from collections.abc import Sequence
from typing import Protocol


class _Function(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def arguments(self) -> str: ...


class _ToolCall(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def function(self) -> _Function: ...


class _Message(Protocol):
    """Any chat message; ``refusal`` / ``tool_calls`` are read optionally."""

    @property
    def role(self) -> str: ...
    @property
    def content(self) -> "str | Sequence[object] | None": ...


def _part_text(part: object) -> str | None:
    if isinstance(part, str):
        return part
    text: object = getattr(part, "text", None)
    return text if isinstance(text, str) else None


def _content_text(content: "str | Sequence[object] | None") -> str | None:
    if content is None or isinstance(content, str):
        return content
    texts = [t for t in map(_part_text, content) if t is not None]
    return "\n".join(texts) if texts else None


def _refusal(message: _Message) -> str | None:
    refusal: object = getattr(message, "refusal", None)
    return refusal if isinstance(refusal, str) else None


def is_refusal(message: _Message) -> bool:
    """True if the message carries a refusal, top-level or as a content part."""
    if _refusal(message) is not None:
        return True
    content = message.content
    if content is None or isinstance(content, str):
        return False
    return any(getattr(p, "type", None) == "refusal" for p in content)


def judged_text(message: _Message) -> str | None:
    """Text a judge should evaluate: refusal plus content, never reasoning.

    Returns None when the message has neither; empty content is kept as ``""``.
    """
    parts = [
        t for t in (_refusal(message), _content_text(message.content)) if t is not None
    ]
    return "\n".join(parts) if parts else None


def transcript(message: _Message) -> str:
    """``[role]: text`` line, with one extra line per tool call."""
    out = f"[{message.role}]: {judged_text(message) or 'empty'}"
    calls: Sequence[_ToolCall] = getattr(message, "tool_calls", None) or []
    for call in calls:
        out += (
            f"\n>[tool_call:{call.function.name}:{call.id}]: {call.function.arguments}"
        )
    return out


def transcripts(messages: Sequence[_Message]) -> str:
    return "\n".join(transcript(m) for m in messages)
