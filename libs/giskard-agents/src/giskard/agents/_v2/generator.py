import asyncio
import weakref
from collections.abc import Sequence
from typing import Any, Literal

from any_llm import AnyLLM
from any_llm.types.completion import ChatCompletion
from pydantic import BaseModel, Field, PrivateAttr

from ..generators._types import GenerationParams
from .chat import Chat, InputMessage, Message, to_wire

Role = Literal["user", "system", "developer"]


class ChatRun:
    """Single-completion workflow returned by ``LLMGenerator.chat``.

    shortcut: no tools, templates or SOM loop; replaced by the shared ChatWorkflow (ENG-2341).
    """

    def __init__(self, generator: "LLMGenerator", messages: list[Message]):
        self.generator = generator
        self.messages = messages

    def chat(self, message: str, role: Role = "user") -> "ChatRun":
        return ChatRun(
            self.generator,
            [*self.messages, InputMessage(role=role, content=message)],
        )

    async def run(self) -> Chat[Any]:
        response = await self.generator.complete(self.messages)
        if not response.choices:  # e.g. provider content filter
            raise ValueError(f"Model {self.generator.model!r} returned no choices")
        return Chat(
            messages=[*self.messages, response.choices[0].message],
            output_model=self.generator.params.response_format,
        )


class LLMGenerator(BaseModel):
    """Generator on any-llm's OpenAI-shaped types (opt-in, ``any-llm`` extra)."""

    model: str = Field(
        description="'<provider>/<model>', e.g. 'gemini/gemini-3.5-flash'"
    )
    api_base: str | None = None
    params: GenerationParams = Field(default_factory=GenerationParams)
    # One client per running loop: its connection pool is bound to that loop.
    _clients: Any = PrivateAttr(default_factory=weakref.WeakKeyDictionary)

    def _client(self) -> tuple[AnyLLM, str]:
        provider, _, name = self.model.partition("/")
        if not name:
            raise ValueError(f"Expected '<provider>/<model>', got {self.model!r}")
        loop = asyncio.get_running_loop()
        # A client holds its loop, so the weak key alone never frees a closed one.
        for closed in [lp for lp in self._clients if lp.is_closed()]:
            del self._clients[closed]
        key = (self.model, self.api_base)
        cached = self._clients.get(loop)
        if cached is None or cached[0] != key:
            # max_retries=0: RetryPolicy (ENG-2343) is meant to be the only retry layer.
            client = AnyLLM.create(
                provider, api_base=self.api_base, unified_exceptions=True, max_retries=0
            )
            cached = self._clients[loop] = (key, client)
        return cached[1], name

    async def complete(
        self, messages: Sequence[Message], params: GenerationParams | None = None
    ) -> ChatCompletion:
        merged = self.params.merge(params)
        kwargs = merged.model_dump(exclude={"tools"}, exclude_unset=True)
        if merged.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in merged.tools
            ]
        client, name = self._client()
        response = await client.acompletion(
            model=name, messages=[to_wire(m) for m in messages], **kwargs
        )
        if not isinstance(response, ChatCompletion):  # stream is never requested
            raise TypeError(f"Unexpected any-llm response: {type(response).__name__}")
        return response

    def chat(
        self,
        message: str,
        role: Role = "user",
    ) -> ChatRun:
        return ChatRun(self, [InputMessage(role=role, content=message)])
