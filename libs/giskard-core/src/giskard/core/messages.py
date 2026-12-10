"""Path-agnostic helpers over chat messages (judged text, transcript, refusal).

Duck-typed on purpose: giskard-core cannot import ``giskard.llm`` (it depends on
us), and the new any-llm path reuses these over its own message types.
"""

from collections.abc import Sequence
from typing import Any


def _part_text(part: Any) -> str | None:
    return part if isinstance(part, str) else getattr(part, "text", None)


def _content_text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    texts = [t for t in map(_part_text, content) if t is not None]
    return "\n".join(texts) if texts else None


def is_refusal(message: Any) -> bool:
    """True if the message carries a refusal, top-level or as a content part."""
    if getattr(message, "refusal", None) is not None:
        return True
    content = getattr(message, "content", None)
    if content is None or isinstance(content, str):
        return False
    return any(getattr(p, "type", None) == "refusal" for p in content)


def judged_text(message: Any) -> str | None:
    """Text a judge should evaluate: refusal plus content, never reasoning.

    Returns None when the message has neither; empty content is kept as ``""``.
    """
    parts = [
        t
        for t in (getattr(message, "refusal", None), _content_text(message.content))
        if t is not None
    ]
    return "\n".join(parts) if parts else None


def transcript(message: Any) -> str:
    """``[role]: text`` line, with one extra line per tool call."""
    out = f"[{message.role}]: {judged_text(message) or 'empty'}"
    for call in getattr(message, "tool_calls", None) or []:
        out += (
            f"\n>[tool_call:{call.function.name}:{call.id}]: {call.function.arguments}"
        )
    return out


def transcripts(messages: Sequence[Any]) -> str:
    return "\n".join(transcript(m) for m in messages)
