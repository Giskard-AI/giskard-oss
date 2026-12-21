import asyncio
import weakref
from collections.abc import AsyncIterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Self, cast, override

from any_llm import AnyLLM
from any_llm.exceptions import (
    GatewayTimeoutError,
    ProviderError,
    RateLimitError,
    UpstreamProviderError,
)
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from giskard.core import BaseRateLimiter
from giskard.llm.types._serialization import close_object_schemas
from giskard.llm.utils import sanitize_schema_name
from pydantic import ConfigDict, Field, PrivateAttr, field_validator

from .._llm_base import BaseLLMGenerator
from ..generators._types import GenerationParams
from ..generators.middleware import (
    CompletionMiddleware,
    RateLimiterMiddleware,
    RetryMiddleware,
    RetryPolicy,
    compose_middlewares,
    update_retry_policy,
)
from .chat import Chat, Message, to_wire

# Serialized scenarios may select a provider. Keep any-llm's keyless
# loopback providers outside the allowlist.
_PROVIDERS = frozenset(
    {
        "openai",
        "gemini",
        "anthropic",
        "azure",
        "azureopenai",
        "bedrock",
        "bedrock_invoke",
        "bedrock_chat",
        "bedrock_responses",
        "bedrock_messages",
        "bedrock_mantle",
        "bedrock_mantle_responses",
        "bedrock_mantle_messages",
    }
)

_RETRYABLE = (RateLimitError, ProviderError, UpstreamProviderError, GatewayTimeoutError)


def _create_client(provider: str, model: str) -> AnyLLM:
    # Never take endpoints from serialized scenarios. They could redirect
    # the provider API key to an attacker's host.
    if provider.startswith("bedrock"):
        try:
            from .bedrock import create_bedrock_client
        except ImportError as exc:
            raise ImportError(
                "Install the Bedrock provider with pip install 'giskard-agents[bedrock]'"
            ) from exc
        return create_bedrock_client(provider, model)

    # Let RetryPolicy handle retries where the SDK supports disabling them.
    if AnyLLM.get_provider_class(provider).MAX_RETRIES_SUPPORT == "unsupported":
        return AnyLLM.create(provider, unified_exceptions=True)
    return AnyLLM.create(provider, unified_exceptions=True, max_retries=0)


@CompletionMiddleware.register("any_llm_retry")
class AnyLLMRetryMiddleware(RetryMiddleware):
    """Retries transient any-llm errors (rate limit, provider/upstream failure, timeout)."""

    @override
    def _should_retry(self, err: Exception) -> bool:
        return isinstance(err, _RETRYABLE)


if TYPE_CHECKING:
    from ..workflow import ChatWorkflow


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

    @staticmethod
    def _split_model(model: str) -> tuple[str, str]:
        provider, _, name = model.partition("/")
        provider = provider.strip().lower()
        if not name:
            raise ValueError(f"Expected '<provider>/<model>', got {model!r}")
        if provider not in _PROVIDERS:
            raise ValueError(
                f"Provider {provider!r} is not allowed; use one of {sorted(_PROVIDERS)}"
            )
        if provider == "bedrock_responses" and name.startswith("openai.gpt-oss-"):
            raise ValueError(
                "GPT-OSS does not support Bedrock Runtime Responses. "
                "Use bedrock_chat/ or bedrock_mantle_responses/ with its Mantle ID."
            )
        return provider, name

    @property
    def _requires_complete_turn(self) -> bool:
        """Require a successful model stop before executing tools or scoring."""
        return self._split_model(self.model)[0].startswith("bedrock")

    @field_validator("model")
    @classmethod
    def _check_model(cls, model: str) -> str:
        cls._split_model(model)
        return model

    def _client(self) -> tuple[AnyLLM, str]:
        provider, name = self._split_model(self.model)
        loop = asyncio.get_running_loop()
        # A client holds its loop, so the weak key alone never frees a closed one.
        for closed in [lp for lp in self._clients if lp.is_closed()]:
            del self._clients[closed]
        key = self.model
        cached = self._clients.get(loop)
        if cached is None or cached[0] != key:
            cached = self._clients[loop] = (key, _create_client(provider, name))
        return cached[1], name

    async def complete(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatCompletion:
        """Complete through retry, rate limiter and user middlewares (outermost first)."""
        response = await self._request(messages, params, metadata, stream=False)
        if not isinstance(response, ChatCompletion):
            raise TypeError(f"Unexpected any-llm response: {type(response).__name__}")
        return response

    async def stream(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream chat completion chunks without replaying a partial response.

        Parameters
        ----------
        messages : Sequence[Message]
            Conversation history in the same format as ``complete``.
        params : GenerationParams | None, optional
            Per-call generation settings.
        metadata : dict[str, Any] | None, optional
            Context for middleware, which wraps opening the stream.

        Yields
        ------
        ChatCompletionChunk
            Text deltas, tool call fragments and any final usage information.
        """
        chunks = await self._request(messages, params, metadata, stream=True)
        if isinstance(chunks, ChatCompletion):
            raise TypeError("Expected a streaming response")
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            if close := getattr(chunks, "aclose", None):
                await close()

    async def _request(
        self,
        messages: Sequence[Message],
        params: GenerationParams | None,
        metadata: dict[str, Any] | None,
        *,
        stream: bool,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        mws: list[CompletionMiddleware] = []
        if self.retry_policy is not None:
            mws.append(AnyLLMRetryMiddleware(retry_policy=self.retry_policy))
        if self.rate_limiter is not None:
            mws.append(RateLimiterMiddleware(rate_limiter=self.rate_limiter))
        mws += self.middlewares

        return await compose_middlewares(partial(self._complete, stream=stream), mws)(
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
        *,
        stream: bool,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        merged = self.params.merge(params)
        kwargs = merged.model_dump(exclude={"tools"}, exclude_unset=True)
        if fmt := kwargs.get("response_format"):
            # A Pydantic class makes the SDK call parse(), which rejects
            # non-strict tools; send the schema ourselves, closed like the legacy
            # translator does. Names must be [a-zA-Z0-9_-] (generics like Foo[int]
            # contain brackets).
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": sanitize_schema_name(fmt.__name__),
                    "schema": close_object_schemas(fmt.model_json_schema()),
                },
            }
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
        if stream:
            kwargs["stream"] = True
        return await client.acompletion(
            model=name,
            messages=[to_wire(Chat.coerce_message(m)) for m in messages],
            **kwargs,
        )

    def chat(
        self,
        message: str,
        role: Literal["user", "assistant", "system", "developer"] = "user",
        *,
        as_template: bool = False,
    ) -> "ChatWorkflow[Any]":
        return self.template_workflow().chat(message, role, as_template=as_template)

    def template(self, template_name: str) -> "ChatWorkflow[Any]":
        return self.template_workflow().template(template_name)

    def template_workflow(self) -> "ChatWorkflow[Any]":
        # Imported here: workflow imports compat, which imports this package.
        from ..workflow import ChatWorkflow

        # shortcut: the static compat.BaseGenerator is legacy-only, so cast.
        return ChatWorkflow(
            generator=cast(Any, self), output_model=self.params.response_format
        )
