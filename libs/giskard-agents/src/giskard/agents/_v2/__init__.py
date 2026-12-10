"""Private any-llm path (opt-in via the ``any-llm`` extra); exposed as ``LLMGenerator``."""

try:
    import any_llm  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "The any-llm path requires the optional 'any-llm' dependency. "
        "Install it with: pip install giskard-agents[any-llm]"
    ) from exc

from .bridge import from_legacy
from .chat import Chat
from .generator import ChatRun, LLMGenerator

__all__ = ["Chat", "ChatRun", "LLMGenerator", "from_legacy"]
