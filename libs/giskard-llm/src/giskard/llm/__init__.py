"""giskard-llm -- lightweight LLM routing over native provider SDKs."""

import warnings
from importlib import import_module
from typing import TYPE_CHECKING, Any

from giskard.core.utils import get_lib_version

from . import chat

if TYPE_CHECKING:  # static types only; at runtime the names resolve lazily below
    from .errors import (
        AuthenticationError,
        BadRequestError,
        LLMError,
        LLMTimeoutError,
        ProviderNotAvailableError,
        RateLimitError,
        ServerError,
        UnsupportedOperationError,
    )
    from .providers.base import CompletionProvider, EmbeddingProvider, ResponseProvider
    from .retry import should_retry
    from .routing import LLMClient, acompletion, aembedding, aresponse, configure, reset
    from .types import (
        ChatMessageParam,
        Choice,
        CompletionResponse,
        EmbeddingData,
        EmbeddingResponse,
        EmbeddingUsage,
        FunctionCallOutputParam,
        FunctionDefParam,
        ResponseFunctionToolCall,
        ResponseOutputItem,
        ResponseOutputText,
        ResponseResult,
        ToolCall,
        ToolCallFunction,
        ToolDefParam,
        Usage,
    )

__version__ = get_lib_version("giskard-llm")

# Top-level names resolve lazily so that only user code touching this deprecated
# API warns; giskard-agents/-checks/-scan import from submodules and stay silent.
_LAZY = {
    "AuthenticationError": ".errors",
    "BadRequestError": ".errors",
    "LLMError": ".errors",
    "LLMTimeoutError": ".errors",
    "ProviderNotAvailableError": ".errors",
    "RateLimitError": ".errors",
    "ServerError": ".errors",
    "UnsupportedOperationError": ".errors",
    "CompletionProvider": ".providers.base",
    "EmbeddingProvider": ".providers.base",
    "ResponseProvider": ".providers.base",
    "should_retry": ".retry",
    "LLMClient": ".routing",
    "acompletion": ".routing",
    "aembedding": ".routing",
    "aresponse": ".routing",
    "configure": ".routing",
    "reset": ".routing",
    "ChatMessageParam": ".types",
    "Choice": ".types",
    "CompletionResponse": ".types",
    "EmbeddingData": ".types",
    "EmbeddingResponse": ".types",
    "EmbeddingUsage": ".types",
    "FunctionCallOutputParam": ".types",
    "FunctionDefParam": ".types",
    "ResponseFunctionToolCall": ".types",
    "ResponseOutputItem": ".types",
    "ResponseOutputText": ".types",
    "ResponseResult": ".types",
    "ToolCall": ".types",
    "ToolCallFunction": ".types",
    "ToolDefParam": ".types",
    "Usage": ".types",
}
_warned = False


def __getattr__(name: str) -> Any:
    global _warned
    if name not in _LAZY:
        # Submodules (`giskard.llm.routing`, ...) keep working, without warning.
        try:
            return import_module(f".{name}", __name__)
        except ModuleNotFoundError as e:
            if e.name != f"{__name__}.{name}":  # a real missing dependency inside it
                raise
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from None
    if not _warned:
        _warned = True
        warnings.warn(
            "giskard-llm is deprecated and will be removed in the next major release "
            "of giskard-agents, giskard-checks and giskard-scan. Use the any-llm "
            "generator of giskard-agents instead (`any_llm` generator kind, install "
            "with `pip install giskard-agents[any-llm]`). Until then it only receives "
            "critical and security fixes.",
            FutureWarning,
            stacklevel=2,
        )
    value = getattr(import_module(_LAZY[name], __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "__version__",
    # Chat functions
    "chat",
    # Functions
    "acompletion",
    "aembedding",
    "aresponse",
    "configure",
    "reset",
    "should_retry",
    # Client
    "LLMClient",
    # Protocols
    "CompletionProvider",
    "EmbeddingProvider",
    "ResponseProvider",
    # Types — Completion
    "CompletionResponse",
    "Choice",
    "ChatMessageParam",
    "Usage",
    # Types — Tools
    "ToolCall",
    "ToolCallFunction",
    "ToolDefParam",
    "FunctionDefParam",
    "FunctionCallOutputParam",
    # Types — Embedding
    "EmbeddingResponse",
    "EmbeddingData",
    "EmbeddingUsage",
    # Types — Response
    "ResponseResult",
    "ResponseOutputText",
    "ResponseFunctionToolCall",
    "ResponseOutputItem",
    # Errors
    "LLMError",
    "AuthenticationError",
    "BadRequestError",
    "RateLimitError",
    "ServerError",
    "LLMTimeoutError",
    "UnsupportedOperationError",
    "ProviderNotAvailableError",
]
