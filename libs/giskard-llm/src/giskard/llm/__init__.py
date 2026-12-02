"""giskard-llm -- lightweight LLM routing over native provider SDKs."""

import warnings

from giskard.core.utils import get_lib_version

from . import chat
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

warnings.warn(
    "giskard-llm is deprecated and will be removed in the next major release "
    "of giskard-agents, giskard-checks and giskard-scan. Use the any-llm "
    "generator of giskard-agents instead (`any_llm` generator kind, install "
    "with `pip install giskard-agents[any-llm]`). Until then it only receives "
    "critical and security fixes; see "
    "https://github.com/Giskard-AI/giskard-oss/blob/main/docs/support-policy.md",
    DeprecationWarning,
    stacklevel=2,
)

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
