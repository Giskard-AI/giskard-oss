from types import SimpleNamespace
from typing import Any

from any_llm.types.completion import ChatCompletionMessage
from giskard.core.messages import transcript
from pydantic import BaseModel, Field

from ..context import RunContext
from ..errors.serializable import Error

# OpenAI-shaped: assistant turns are any-llm models, everything else plain dicts.
type Message = ChatCompletionMessage | dict[str, Any]


def _view(message: Message) -> Any:
    """Attribute view of a message so the shared ``core.messages`` helpers apply."""
    if isinstance(message, ChatCompletionMessage):
        return message
    content = message.get("content")
    if isinstance(content, list):
        content = [
            SimpleNamespace(type=p.get("type"), text=p.get("text")) for p in content
        ]
    return SimpleNamespace(role=message["role"], content=content)


class Chat[OutputType: BaseModel](BaseModel):
    messages: list[Message]
    output_model: type[OutputType] | None = Field(default=None)
    context: RunContext = Field(default_factory=RunContext)
    error: Error | None = None

    @property
    def last(self) -> Message:
        return self.messages[-1]

    @property
    def transcript(self) -> str:
        return "\n".join(transcript(_view(m)) for m in self.messages)

    @property
    def output(self) -> OutputType:
        if self.output_model is None:
            raise ValueError("Output model not set")
        last = self.last
        if not isinstance(last, ChatCompletionMessage):
            raise ValueError("Last message is not an assistant message")
        if last.content is None:
            raise ValueError("Last message has no output text")
        return self.output_model.model_validate_json(last.content)

    @property
    def failed(self) -> bool:
        return self.error is not None

    def clone(
        self, deep: bool = True, preserve_context: bool = True
    ) -> "Chat[OutputType]":
        cloned = self.model_copy(deep=deep)
        if preserve_context:
            cloned.context = self.context
        return cloned

    def add(self, message: Message) -> "Chat[OutputType]":
        self.messages.append(message)
        return self
