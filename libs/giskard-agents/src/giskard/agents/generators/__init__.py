from typing import TYPE_CHECKING, Any

from ._types import GenerationParams
from .base import BaseGenerator
from .giskard_llm_generator import GiskardLLMGenerator, GiskardLLMRetryMiddleware
from .middleware import (
    CompletionMiddleware,
    RateLimiterMiddleware,
    RetryMiddleware,
    RetryPolicy,
)

Generator = GiskardLLMGenerator

if TYPE_CHECKING:
    # Only imported for type checkers; the real import requires the optional
    # 'litellm' extra and happens lazily via ``__getattr__``.
    from .any_llm_generator import AnyLLMGenerator, AnyLLMRetryMiddleware
    from .litellm_generator import LiteLLMGenerator, LiteLLMRetryMiddleware

__all__ = [
    "AnyLLMGenerator",
    "AnyLLMRetryMiddleware",
    "Generator",
    "GenerationParams",
    "BaseGenerator",
    "GiskardLLMGenerator",
    "GiskardLLMRetryMiddleware",
    "LiteLLMGenerator",
    "LiteLLMRetryMiddleware",
    "CompletionMiddleware",
    "RetryMiddleware",
    "RetryPolicy",
    "RateLimiterMiddleware",
]


_LITELLM_ATTRS = {"LiteLLMGenerator", "LiteLLMRetryMiddleware"}
_ANY_LLM_ATTRS = {"AnyLLMGenerator", "AnyLLMRetryMiddleware"}


def __getattr__(name: str) -> Any:
    if name in _LITELLM_ATTRS:
        # Triggers ImportError with an install hint if the extra is missing.
        from . import litellm_generator

        return getattr(litellm_generator, name)
    if name in _ANY_LLM_ATTRS:
        from . import any_llm_generator

        return getattr(any_llm_generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
