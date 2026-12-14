import asyncio
import weakref
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal, Self, override

from any_llm import AnyLLM
from any_llm.exceptions import (
    GatewayTimeoutError,
    ProviderError,
    RateLimitError,
    UpstreamProviderError,
)
from any_llm.types.completion import ChatCompletion
from giskard.core import BaseRateLimiter, Discriminated, discriminated_base
from pydantic import ConfigDict, Field, PrivateAttr

from ..generators._types import GenerationParams
from ..generators.middleware import (
    CompletionMiddleware,
    RateLimiterMiddleware,
    RetryMiddleware,
    RetryPolicy,
    compose_middlewares,
    update_retry_policy,
)
from .chat import Chat, InputMessage, Message, to_wire

Role = Literal["user", "system", "developer"]


_RETRYABLE = (RateLimitError, ProviderError, UpstreamProviderError, GatewayTimeoutError)


@CompletionMiddleware.register("any_llm_retry")
class AnyLLMRetryMiddleware(RetryMiddleware):
    """Retries transient any-llm errors (rate limit, provider/upstream failure, timeout)."""

    @override
    def _should_retry(self, err: Exception) -> bool:
        return isinstance(err, _RETRYABLE)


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


@discriminated_base
class BaseLLMGenerator(Discriminated, ABC):
    """Abstract base of any-llm-path generators, separate from the legacy ``BaseGenerator``.

    Kinds share the one global registry, so a legacy kind never resolves here and
    loading never migrates a legacy config to the new path.
    """

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatCompletion: ...


@BaseLLMGenerator.register("any_llm")
class LLMGenerator(BaseLLMGenerator):
    """Generator on any-llm's OpenAI-shaped types (opt-in, ``any-llm`` extra).

    Unknown fields are rejected so a typo'd ``retry_polcy`` is an error, not a
    silently dropped setting (same rule as ``BaseGenerator``).
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        description="'<provider>/<model>', e.g. 'gemini/gemini-3.5-flash'"
    )
    params: GenerationParams = Field(default_factory=GenerationParams)
    # Retries on by default, like ``GiskardLLMGenerator``; pass ``None`` to disable.
    retry_policy: RetryPolicy | None = Field(default_factory=RetryPolicy)
    rate_limiter: BaseRateLimiter | None = None
    # Receive any-llm types: ``Sequence[Message]`` in, ``ChatCompletion`` out.
    middlewares: list[CompletionMiddleware] = Field(default_factory=list)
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
        key = self.model
        cached = self._clients.get(loop)
        if cached is None or cached[0] != key:
            # max_retries=0: RetryPolicy is the only retry layer.
            # No api_base: the endpoint comes only from the provider's env var
            # (e.g. OPENAI_BASE_URL), never from serialized scenarios, which could
            # otherwise redirect the provider API key to an attacker's host.
            client = AnyLLM.create(provider, unified_exceptions=True, max_retries=0)
            cached = self._clients[loop] = (key, client)
        return cached[1], name

    async def complete(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatCompletion:
        """Complete through retry, rate limiter and user middlewares (outermost first)."""
        mws: list[CompletionMiddleware] = []
        if self.retry_policy is not None:
            mws.append(AnyLLMRetryMiddleware(retry_policy=self.retry_policy))
        if self.rate_limiter is not None:
            mws.append(RateLimiterMiddleware(rate_limiter=self.rate_limiter))
        mws += self.middlewares

        return await compose_middlewares(self._complete, mws)(
            messages, params, metadata
        )

    def with_retries(
        self,
        max_attempts: int,
        *,
        base_delay: float | None = None,
        max_delay: float | None = None,
    ) -> Self:
        """Return a copy with an updated retry policy."""
        policy = update_retry_policy(
            self.retry_policy, max_attempts, base_delay, max_delay
        )
        return self.model_copy(update={"retry_policy": policy})

    def with_rate_limiter(self, rate_limiter: BaseRateLimiter | str | None) -> Self:
        """Return a copy with the given rate limiter."""
        if isinstance(rate_limiter, str):
            rate_limiter = BaseRateLimiter.from_id(rate_limiter)
        return self.model_copy(update={"rate_limiter": rate_limiter})

    async def _complete(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None,
        metadata: dict[str, Any] | None,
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
