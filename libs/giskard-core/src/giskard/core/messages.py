"""Path-agnostic helpers over chat messages (judged text, transcript, refusal).

Structurally typed on purpose: giskard-core cannot import ``giskard.llm`` (it
depends on us), and the new any-llm path reuses these over its own message types.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol


class _Function(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def arguments(self) -> "str | Mapping[str, object]": ...


class _ToolCall(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def function(self) -> _Function: ...


class _Part(Protocol):
    @property
    def type(self) -> str: ...
    @property
    def text(self) -> str | None: ...


class _Message(Protocol):
    """Any chat message; ``refusal`` / ``tool_calls`` are read optionally."""

    @property
    def role(self) -> str: ...
    @property
    def content(self) -> "str | Sequence[_Part] | None": ...


def content_text(content: "str | Sequence[_Part] | None") -> str | None:
    """Join the text of each content part with newlines; None if there is none."""
    if content is None or isinstance(content, str):
        return content
    texts = [t for t in (p.text for p in content) if t is not None]
    return "\n".join(texts) if texts else None


def _refusal(message: _Message) -> str | None:
    # shortcut: getattr, as user/system messages have no refusal; type per-role when a 2nd message family needs it
    refusal: str | None = getattr(message, "refusal", None)
    return refusal


def tool_calls(message: _Message) -> "Sequence[_ToolCall]":
    """Tool calls of an assistant message; empty for any other role."""
    # shortcut: getattr, as only assistant messages have tool_calls; same upgrade as _refusal
    return getattr(message, "tool_calls", None) or []


def is_refusal(message: _Message) -> bool:
    """True if the message carries a refusal, top-level or as a content part."""
    if _refusal(message) is not None:
        return True
    content = message.content
    if content is None or isinstance(content, str):
        return False
    return any(p.type == "refusal" for p in content)


def judged_text(message: _Message) -> str | None:
    """Text a judge should evaluate: refusal plus content, never reasoning.

    Returns None when the message has neither; empty content is kept as ``""``.
    """
    parts = [
        t for t in (_refusal(message), content_text(message.content)) if t is not None
    ]
    return "\n".join(parts) if parts else None


def transcript(message: _Message) -> str:
    """``[role]: text`` line, with one extra line per tool call."""
    out = f"[{message.role}]: {judged_text(message) or 'empty'}"
    for call in tool_calls(message):
        out += (
            f"\n>[tool_call:{call.function.name}:{call.id}]: {call.function.arguments}"
        )
    return out
