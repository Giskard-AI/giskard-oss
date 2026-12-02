"""Opt-in any-llm backed generator (phase 1, transitional).

Install the optional dependency with::

    pip install giskard-agents[any-llm]

Importing this module is safe without any-llm; instantiation raises ImportError.
The adapter below (giskard message types <-> any-llm's OpenAI-shaped objects) and
the ``extra_content`` carrier are deleted once the message types become
OpenAI-shaped.
"""

import json
from collections.abc import Sequence
from typing import Any, override

from giskard.llm.types import ChatMessage, CompletionResponse, ToolDefParam
from pydantic import Field

from ..tools import Tool
from ._any_llm_models import client_kwargs
from ._any_llm_models import split_model as _split_model  # noqa: F401  (re-exported)
from ._types import GenerationParams
from .base import BaseGenerator
from .middleware import CompletionMiddleware, RetryMiddleware, RetryPolicy


def _import_any_llm() -> Any:
    try:
        import any_llm

        return any_llm
    except ImportError as exc:
        raise ImportError(
            "AnyLLMGenerator requires the optional 'any-llm' dependency. "
            "Install it with: pip install giskard-agents[any-llm]"
        ) from exc


def _should_retry(err: Exception) -> bool:
    any_llm = _import_any_llm()
    # status_code None means a timeout or connection error (see any_llm.exceptions).
    status = getattr(err, "status_code", None)
    return isinstance(err, any_llm.RateLimitError) or (
        isinstance(err, any_llm.ProviderError) and (status is None or status >= 500)
    )


@CompletionMiddleware.register("any_llm_retry")
class AnyLLMRetryMiddleware(RetryMiddleware):
    """Retries any-llm rate limits and provider errors that are timeouts or 5xx."""

    @override
    def _should_retry(self, err: Exception) -> bool:
        return _should_retry(err)


def _to_wire(message: ChatMessage) -> dict[str, Any]:
    """OpenAI chat wire dict. Keeps ``extra_content`` (replay state) for any-llm."""
    wire = message.model_dump(mode="json")
    wire.pop("reasoning", None)  # display-only, never sent back
    for call in wire.get("tool_calls") or []:
        call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
    return wire


def _to_giskard(response: Any) -> CompletionResponse:
    """any-llm ``ChatCompletion`` -> giskard ``CompletionResponse``."""
    data = response.model_dump(exclude_none=True)
    for choice in data["choices"]:
        message = choice["message"]
        reasoning = message.get("reasoning")
        if isinstance(reasoning, dict):  # any-llm wraps it as {"content": ...}
            message["reasoning"] = reasoning.get("content")
    return CompletionResponse.model_validate(data)


@BaseGenerator.register("any_llm")
class AnyLLMGenerator(BaseGenerator):
    """A generator backed by any-llm."""

    model: str = Field(
        description="The model identifier to use (e.g. 'gemini/gemini-3.5-flash'). "
        "Legacy 'google/', 'azure/' and 'azure_ai/' prefixes are aliased."
    )
    api_base: str | None = Field(
        default=None, description="Override the provider base URL."
    )
    api_version: str | None = Field(
        default=None,
        description="Azure only: dated versions are dropped with a warning; "
        "'preview' selects the preview query value; 'v1' is accepted.",
    )
    retry_policy: RetryPolicy | None = Field(default_factory=RetryPolicy)

    def model_post_init(self, __context: Any) -> None:
        """Fail fast if any-llm is not installed."""
        super().model_post_init(__context)
        _import_any_llm()

    @override
    def _create_retry_middleware(self) -> AnyLLMRetryMiddleware | None:
        if self.retry_policy is None:
            return None
        return AnyLLMRetryMiddleware(retry_policy=self.retry_policy)

    def _serialize_tools(self, tools: list[Tool]) -> list[ToolDefParam]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_schema,
                },
            }
            for t in tools
        ]

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        any_llm = _import_any_llm()
        kwargs = params.model_dump(exclude={"tools"}, exclude_unset=True)
        if params.tools:
            kwargs["tools"] = self._serialize_tools(params.tools)
        provider, model = _split_model(self.model)
        # unified_exceptions: raise any-llm's own exceptions, not the SDK's.
        client = any_llm.AnyLLM.create(
            provider,
            unified_exceptions=True,
            **client_kwargs(self.model, self.api_base, self.api_version),
        )
        response = await client.acompletion(
            model=model,
            messages=[_to_wire(m) for m in messages],
            **kwargs,
        )
        return _to_giskard(response)
