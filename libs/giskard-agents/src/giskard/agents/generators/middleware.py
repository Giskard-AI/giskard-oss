"""Completion middleware pipeline for generators.

Middleware intercepts the completion call, wrapping the inner function with
cross-cutting concerns (retries, rate limiting, logging, ...).  Each middleware
is a Pydantic model in a discriminated union, so the full pipeline serializes
and round-trips via ``model_dump_json`` / ``model_validate_json``.
"""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from functools import reduce
from typing import Any, ClassVar

import tenacity as t
from giskard.core import BaseRateLimiter, Discriminated, discriminated_base
from pydantic import BaseModel, ConfigDict, Field

from ._types import GenerationParams

# Middleware is shared by both paths, so messages and responses are typed ``Any``:
# - legacy path: ``Sequence[ChatMessage]`` in, ``giskard.llm.types.CompletionResponse`` out;
# - any-llm path: ``Sequence[giskard.agents._v2.chat.Message]`` in,
#   ``any_llm.types.completion.ChatCompletion`` out.
# A user middleware that inspects them must handle the types of the path it is attached to.
# shortcut: Any instead of a precise union (would import any-llm here); revisit if middleware gets typed helpers.
type NextFn = Callable[
    [
        Sequence[Any],
        GenerationParams | None,
        dict[str, Any] | None,
    ],
    Awaitable[Any],
]


@discriminated_base
class CompletionMiddleware(Discriminated, ABC):
    """Base class for completion middleware.

    Subclasses wrap the ``next_fn`` with cross-cutting logic (retries,
    throttling, caching, logging, …) and must be registered with
    ``@CompletionMiddleware.register("name")``.

    Unknown fields are rejected (``extra="forbid"``). Without this, pydantic
    silently drops unrecognized keys: a persisted pipeline referencing a
    renamed field would fall back to that field's default, so the middleware
    would round-trip "successfully" while throttling or retrying with the
    wrong configuration.
    """

    # Rationale and the subclass rule: see ``Discriminated`` in giskard-core.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    @abstractmethod
    async def call(
        self,
        messages: Sequence[Any],
        params: GenerationParams | None,
        metadata: dict[str, Any] | None,
        next_fn: NextFn,
    ) -> Any:
        """Invoke the middleware, calling *next_fn* to continue the chain."""


class RetryPolicy(BaseModel):
    """Configuration for retry behavior."""

    max_attempts: int = Field(default=3)
    base_delay: float = Field(default=1.0)
    max_delay: float | None = Field(default=None)


@CompletionMiddleware.register("retry")
class RetryMiddleware(CompletionMiddleware):
    """Retries failed completions with jittered exponential back-off (tenacity).

    Override ``_should_retry`` in subclasses for provider-specific logic.
    """

    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)

    def _should_retry(self, err: Exception) -> bool:  # noqa: ARG002
        """Return ``True`` if *err* warrants a retry. Default: retry all Exceptions."""
        return True

    async def call(
        self,
        messages: Sequence[Any],
        params: GenerationParams | None,
        metadata: dict[str, Any] | None,
        next_fn: NextFn,
    ) -> Any:
        policy = self.retry_policy
        # Jitter spreads out callers that failed together (e.g. on a shared rate
        # limit) so they don't all retry at the same instant.
        wait_kwargs: dict[str, float] = {
            "initial": policy.base_delay,
            "jitter": policy.base_delay,
        }
        if policy.max_delay is not None:
            wait_kwargs["max"] = policy.max_delay

        retrier = t.AsyncRetrying(
            stop=t.stop_after_attempt(policy.max_attempts),
            wait=t.wait_exponential_jitter(**wait_kwargs),
            retry=self._tenacity_retry_condition,
            reraise=True,
        )

        return await retrier(next_fn, messages, params, metadata)

    def _tenacity_retry_condition(self, retry_state: t.RetryCallState) -> bool:
        if retry_state.outcome is None or not retry_state.outcome.failed:
            return False
        error = retry_state.outcome.exception()
        # Cancellation and other BaseException control flow must propagate unchanged.
        return isinstance(error, Exception) and self._should_retry(error)


@CompletionMiddleware.register("rate_limiter")
class RateLimiterMiddleware(CompletionMiddleware):
    """Throttles completions through a :class:`BaseRateLimiter`."""

    rate_limiter: BaseRateLimiter

    async def call(
        self,
        messages: Sequence[Any],
        params: GenerationParams | None,
        metadata: dict[str, Any] | None,
        next_fn: NextFn,
    ) -> Any:
        async with self.rate_limiter.throttle():
            return await next_fn(messages, params, metadata)


def compose_middlewares(
    core: NextFn, middlewares: Sequence[CompletionMiddleware]
) -> NextFn:
    """Wrap *core* in *middlewares*, first item outermost."""

    def wrap(next_fn: NextFn, mw: CompletionMiddleware) -> NextFn:
        async def wrapped(
            messages: Sequence[Any],
            params: GenerationParams | None,
            metadata: dict[str, Any] | None,
        ) -> Any:
            return await mw.call(messages, params, metadata, next_fn)

        return wrapped

    return reduce(wrap, reversed(middlewares), core)


def update_retry_policy(
    policy: RetryPolicy | None,
    max_attempts: int,
    base_delay: float | None = None,
    max_delay: float | None = None,
) -> RetryPolicy:
    """Copy of *policy* (default if None) with the given fields overridden."""
    updates: dict[str, Any] = {"max_attempts": max_attempts}
    if base_delay is not None:
        updates["base_delay"] = base_delay
    if max_delay is not None:
        updates["max_delay"] = max_delay
    return (policy or RetryPolicy()).model_copy(update=updates)
