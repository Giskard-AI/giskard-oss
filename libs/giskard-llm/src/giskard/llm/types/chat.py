from collections.abc import Sequence
from typing import ClassVar, Literal

from giskard.core import messages as _core_messages
from pydantic import Field

from ._base import ArgumentDict, Base64Bytes, _BaseModel

# -- Utility functions -------------------------------------------------------------


# -- Chat content types -------------------------------------------------------------


class TextContent(_BaseModel):
    type: Literal["text"] = "text"
    text: str
    thought_signature: Base64Bytes | None = Field(
        default=None, repr=False
    )  # Gemini-specific

    _wire_excluded: ClassVar[frozenset[str]] = frozenset({"thought_signature"})


class RefusalContent(_BaseModel):
    type: Literal["refusal"] = "refusal"
    refusal: str

    @property
    def text(self) -> str:
        return self.refusal


CompletionContent = TextContent | RefusalContent

# -- Chat Message types -------------------------------------------------------------


class ToolCallFunction(_BaseModel):
    name: str
    arguments: ArgumentDict


class ToolCall(_BaseModel):
    type: Literal["function"] = "function"
    id: str
    function: ToolCallFunction
    thought_signature: Base64Bytes | None = Field(
        default=None, repr=False
    )  # Gemini-specific

    _wire_excluded: ClassVar[frozenset[str]] = frozenset({"thought_signature"})


class SystemMessage(_BaseModel):
    role: Literal["system"] = "system"
    content: str | Sequence[TextContent]

    @property
    def text(self) -> str | None:
        return _core_messages.content_text(self.content)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


class DeveloperMessage(_BaseModel):
    role: Literal["developer"] = "developer"
    content: str | Sequence[TextContent]

    @property
    def text(self) -> str | None:
        return _core_messages.content_text(self.content)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


class UserMessage(_BaseModel):
    role: Literal["user"] = "user"
    content: str | Sequence[TextContent]

    @property
    def text(self) -> str | None:
        return _core_messages.content_text(self.content)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


class AssistantMessage(_BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | Sequence[CompletionContent] | None = None
    refusal: str | None = None
    tool_calls: Sequence[ToolCall] | None = None
    # Reasoning never contributes to ``text`` / ``transcript``: those are what checks
    # and judges evaluate, and must only contain the visible answer. It is also never
    # sent back to a provider.
    reasoning: str | None = None

    _wire_excluded: ClassVar[frozenset[str]] = frozenset({"reasoning"})

    @property
    def is_refusal(self) -> bool:
        return _core_messages.is_refusal(self)

    @property
    def text(self) -> str | None:
        return _core_messages.judged_text(self)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


class ToolMessage(_BaseModel):
    role: Literal["tool"] = "tool"
    content: str | Sequence[TextContent]
    tool_call_id: str

    @property
    def text(self) -> str | None:
        return _core_messages.content_text(self.content)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


class FunctionMessage(_BaseModel):
    content: str | None = None
    name: str
    role: Literal["function"] = "function"

    @property
    def text(self) -> str | None:
        return _core_messages.content_text(self.content)

    @property
    def transcript(self) -> str:
        return _core_messages.transcript(self)


ChatMessage = (
    SystemMessage
    | DeveloperMessage
    | UserMessage
    | AssistantMessage
    | ToolMessage
    | FunctionMessage
)
