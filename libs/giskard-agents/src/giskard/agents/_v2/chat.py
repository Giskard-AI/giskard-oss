import json
from typing import Any, Literal

from any_llm.types.completion import ChatCompletionMessage
from giskard.core.messages import transcript
from pydantic import BaseModel, ConfigDict, Field

from ..context import RunContext
from ..errors.serializable import Error


class ContentPart(BaseModel):
    """One part of a multimodal turn; extra keys (``image_url``...) pass through."""

    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None


class InputMessage(BaseModel):
    """A non-assistant turn (user, system, developer or tool) sent to the model."""

    role: Literal["user", "system", "developer", "tool"]
    content: str | list[ContentPart]
    tool_call_id: str | None = None


# Assistant turns are the provider's reply type; everything else is ours.
type Message = ChatCompletionMessage | InputMessage


def to_wire(message: Message) -> dict[str, Any]:
    """OpenAI-format dict for any-llm, without unset (None) fields."""
    # Reasoning is replayed: Anthropic rebuilds its signed thinking block from it
    # and DeepSeek-style backends take it as-is.
    dumped = message.model_dump(exclude_none=True)
    # Legacy AssistantMessage stores arguments as a dict. OpenAI wire format,
    # and any-llm's Function type, require a JSON string.
    calls = dumped.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                function["arguments"] = json.dumps(
                    arguments if arguments is not None else {}
                )
    return dumped


class Chat[OutputType: BaseModel](BaseModel):
    messages: list[Message]
    output_model: type[OutputType] | None = Field(default=None)
    context: RunContext = Field(default_factory=RunContext)
    error: Error | None = None

    @staticmethod
    def build_message(role: str, text: str) -> Message:
        """Construction seam used by the shared workflow."""
        if role == "assistant":
            return ChatCompletionMessage(role="assistant", content=text)
        return InputMessage.model_validate({"role": role, "content": text})

    @staticmethod
    def coerce_message(message: Any) -> Message:
        """Accept a legacy message and convert it; new-path messages pass through."""
        if isinstance(message, ChatCompletionMessage | InputMessage):
            return message
        if isinstance(message, dict):
            if message.get("role") == "assistant":
                return ChatCompletionMessage.model_validate(message)
            return InputMessage.model_validate(message)
        from .bridge import legacy_message  # bridge imports this module

        return legacy_message(message)

    @staticmethod
    def build_tool_message(tool_call_id: str, content: str) -> Message:
        return InputMessage(role="tool", content=content, tool_call_id=tool_call_id)

    @property
    def last(self) -> Message:
        return self.messages[-1]

    @property
    def transcript(self) -> str:
        return "\n".join(transcript(m) for m in self.messages)

    @property
    def output(self) -> OutputType:
        if self.output_model is None:
            raise ValueError("Output model not set")
        last = self.last
        if not isinstance(last, ChatCompletionMessage):
            raise ValueError("Last message is not an assistant message")
        if not isinstance(last.content, str):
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
