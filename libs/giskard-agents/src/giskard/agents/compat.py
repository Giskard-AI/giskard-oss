"""Annotation/``isinstance`` aliases spanning the legacy and any-llm paths.

The any-llm member is added only when the ``any-llm`` extra is installed; it is
resolved on first attribute access so that importing this module never imports
any-llm.
"""

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

from giskard.llm.types import ChatMessage as LegacyChatMessage

from .chat import LegacyChat
from .generators import LegacyBaseGenerator

if TYPE_CHECKING:
    # shortcut: statically legacy-only; widen once ENG-2341 gives the new path
    # template()/ChatWorkflow, which checks and scan consumers call on these types.
    Chat = LegacyChat
    BaseGenerator = LegacyBaseGenerator
    ChatMessage = LegacyChatMessage

__all__ = ["Chat", "BaseGenerator", "ChatMessage"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    legacy = {
        "Chat": LegacyChat,
        "BaseGenerator": LegacyBaseGenerator,
        "ChatMessage": LegacyChatMessage,
    }[name]
    value: Any = legacy
    if find_spec("any_llm") is not None:
        from ._v2 import Chat as NewChat
        from ._v2 import LLMGenerator
        from ._v2.chat import Message

        value = (
            legacy
            | {
                "Chat": NewChat,
                "BaseGenerator": LLMGenerator,
                "ChatMessage": Message.__value__,
            }[name]
        )
    globals()[name] = value
    return value
