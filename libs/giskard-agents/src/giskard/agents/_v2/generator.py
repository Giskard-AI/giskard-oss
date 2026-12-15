import asyncio
import weakref
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, cast, override

from any_llm import AnyLLM
from any_llm.exceptions import (
    GatewayTimeoutError,
    ProviderError,
    RateLimitError,
    UpstreamProviderError,
)
from any_llm.types.completion import ChatCompletion
from giskard.core import BaseRateLimiter, Discriminated, discriminated_base
from giskard.llm.types._serialization import close_object_schemas
from giskard.llm.utils import sanitize_schema_name
from pydantic import ConfigDict, Field, PrivateAttr, field_validator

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

# shortcut: fixed list mirroring the legacy registry (any-llm has ~55 providers,
# incl. keyless loopback ones); make it configurable when a new provider is needed.
_PROVIDERS = frozenset({"openai", "gemini", "anthropic", "azure", "azureopenai"})

_RETRYABLE = (RateLimitError, ProviderError, UpstreamProviderError, GatewayTimeoutError)


@CompletionMiddleware.register("any_llm_retry")
class AnyLLMRetryMiddleware(RetryMiddleware):
    """Retries transient any-llm errors (rate limit, provider/upstream failure, timeout)."""

    @override
    def _should_retry(self, err: Exception) -> bool:
        return isinstance(err, _RETRYABLE)


if TYPE_CHECKING:
    from ..workflow import ChatWorkflow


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
        return provider, name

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
            # max_retries=0: RetryPolicy is the only retry layer (providers that
            # cannot set it, e.g. azure, reject the argument, so it is omitted).
            # No api_base: the endpoint comes only from the provider's env var
            # (e.g. OPENAI_BASE_URL), never from serialized scenarios, which could
            # otherwise redirect the provider API key to an attacker's host.
            retries: dict[str, Any] = (
                {}
                if AnyLLM.get_provider_class(provider).MAX_RETRIES_SUPPORT
                == "unsupported"
                else {"max_retries": 0}
            )
            client = AnyLLM.create(provider, unified_exceptions=True, **retries)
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
        response = await client.acompletion(
            model=name,
            messages=[to_wire(Chat.coerce_message(m)) for m in messages],
            **kwargs,
        )
        if not isinstance(response, ChatCompletion):  # stream is never requested
            raise TypeError(f"Unexpected any-llm response: {type(response).__name__}")
        return response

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
