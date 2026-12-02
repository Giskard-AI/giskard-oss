"""PROTOTYPE: generator backed by ``any-llm`` instead of ``giskard-llm`` routing."""

import json
from collections.abc import Sequence
from typing import Any, override

from any_llm import (  # pyright: ignore[reportMissingImports]  # dep intentionally undeclared in the prototype
    ProviderError,
    RateLimitError,
    acompletion,
)
from giskard.llm.types import ChatMessage, CompletionResponse, ToolDefParam
from pydantic import Field

from ..tools import Tool
from ._types import GenerationParams
from .base import BaseGenerator
from .middleware import CompletionMiddleware, RetryMiddleware, RetryPolicy


def _should_retry(err: Exception) -> bool:
    # status_code None == timeout / connection error (see any_llm.exceptions)
    status = getattr(err, "status_code", None)
    return isinstance(err, RateLimitError) or (
        isinstance(err, ProviderError) and (status is None or status >= 500)
    )


@CompletionMiddleware.register("any_llm_retry")
class AnyLLMRetryMiddleware(RetryMiddleware):
    @override
    def _should_retry(self, err: Exception) -> bool:
        return _should_retry(err)


def _tool_def(t: Tool) -> ToolDefParam:
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters_schema,
        },
    }


def _to_wire(m: ChatMessage) -> dict[str, Any]:
    """OpenAI chat wire dict; keeps extra_content (any-llm's signature carrier)."""
    d = m.model_dump(mode="json")
    for tc in d.get("tool_calls") or []:
        tc["function"]["arguments"] = json.dumps(tc["function"]["arguments"])
    return d


def _to_giskard(resp: Any) -> CompletionResponse:
    """OpenAI-shaped any-llm ChatCompletion -> giskard CompletionResponse."""
    data = resp.model_dump(exclude_none=True)
    for ch in data["choices"]:
        msg = ch["message"]
        r = msg.get("reasoning")
        if isinstance(r, dict):
            msg["reasoning"] = r.get("content")
    return CompletionResponse.model_validate(data)


@BaseGenerator.register("any_llm")
class AnyLLMGenerator(BaseGenerator):
    """``model`` is any-llm ``provider/model`` (e.g. ``gemini/gemini-3.5-flash``)."""

    model: str = Field(description="any-llm 'provider/model' id")
    api_base: str | None = None
    retry_policy: RetryPolicy | None = Field(default_factory=RetryPolicy)

    @override
    def _create_retry_middleware(self) -> AnyLLMRetryMiddleware | None:
        if self.retry_policy is None:
            return None
        return AnyLLMRetryMiddleware(retry_policy=self.retry_policy)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        kw = params.model_dump(exclude={"tools"}, exclude_unset=True)
        if params.tools:
            kw["tools"] = [_tool_def(t) for t in params.tools]
        if self.api_base:
            kw["api_base"] = self.api_base
        resp = await acompletion(
            model=self.model,
            messages=[_to_wire(m) for m in messages],
            **kw,
        )
        return _to_giskard(resp)
