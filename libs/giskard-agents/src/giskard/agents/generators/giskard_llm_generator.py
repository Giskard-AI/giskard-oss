import warnings
from collections.abc import Sequence
from typing import Any, override

from giskard.llm.retry import should_retry
from giskard.llm.routing import acompletion
from giskard.llm.types import ChatMessage, CompletionResponse, ToolDefParam
from pydantic import Field

from ..tools import Tool
from ._types import GenerationParams
from .base import BaseGenerator
from .middleware import CompletionMiddleware, RetryMiddleware, RetryPolicy

_warned = False


def _warn_deprecated() -> None:
    global _warned
    if _warned:
        return
    _warned = True
    warnings.warn(
        "GiskardLLMGenerator (giskard-llm) is deprecated and will be removed in "
        "the next major release. Use the any-llm generator instead (`any_llm` "
        "generator kind, install with `pip install giskard-agents[any-llm]`). "
        "Until then it only receives critical and security fixes; see "
        "https://github.com/Giskard-AI/giskard-oss/blob/main/docs/support-policy.md",
        DeprecationWarning,
        stacklevel=3,
    )


@CompletionMiddleware.register("giskard_llm_retry")
class GiskardLLMRetryMiddleware(RetryMiddleware):
    """Retry middleware that checks error types for retry eligibility."""

    @override
    def _should_retry(self, err: Exception) -> bool:
        return should_retry(err)


@BaseGenerator.register("giskard_llm")
class GiskardLLMGenerator(BaseGenerator):
    """A generator for creating chat completion pipelines."""

    model: str = Field(
        description="The model identifier to use (e.g. 'google/gemini-3.5-flash')"
    )
    retry_policy: RetryPolicy | None = Field(default_factory=RetryPolicy)

    @override
    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        _warn_deprecated()

    @override
    def _create_retry_middleware(self) -> GiskardLLMRetryMiddleware | None:
        if self.retry_policy is None:
            return None
        return GiskardLLMRetryMiddleware(retry_policy=self.retry_policy)

    def _serialize_tools(self, tools: list[Tool]) -> list[ToolDefParam]:
        """Convert ``Tool`` objects to the OpenAI function-calling format."""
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
        wire_params = params.model_dump(exclude={"tools"}, exclude_unset=True)
        wire_tools = self._serialize_tools(params.tools) if params.tools else []
        if wire_tools:
            wire_params["tools"] = wire_tools
        if metadata:
            wire_params["metadata"] = metadata

        return await acompletion(messages=messages, model=self.model, **wire_params)
