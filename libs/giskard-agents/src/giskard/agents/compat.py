"""Annotation/``isinstance`` aliases spanning the legacy and any-llm paths.

The any-llm member is added only when the ``any-llm`` extra is installed; it is
resolved on first attribute access so that importing this module never imports
any-llm.
"""

import sys
from functools import cache
from importlib.util import find_spec
from typing import TYPE_CHECKING, Annotated, Any

from giskard.llm.types import ChatMessage as LegacyChatMessage
from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler, TypeAdapter
from pydantic import ValidationError as PydanticValidationError
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from .chat import LegacyChat
from .generators import LegacyBaseGenerator

if TYPE_CHECKING:
    # shortcut: statically legacy-only; widen once ENG-2341 gives the new path
    # template()/ChatWorkflow, which checks and scan consumers call on these types.
    Chat = LegacyChat
    BaseGenerator = LegacyBaseGenerator
    ChatMessage = LegacyChatMessage

__all__ = [
    "Chat",
    "BaseGenerator",
    "ChatMessage",
    "ChatField",
    "BaseGeneratorField",
    "ChatMessageField",
    "is_base_generator",
]

_NEW_PATH_MODULE = f"{__package__}._v2"


@cache
def _legacy_adapter(name: str) -> TypeAdapter[Any]:
    return TypeAdapter(_legacy(name))


@cache
def _full_adapter(name: str) -> TypeAdapter[Any]:
    return TypeAdapter(globals().get(name) or __getattr__(name))


def _legacy(name: str) -> Any:
    return {
        "Chat": LegacyChat,
        "BaseGenerator": LegacyBaseGenerator,
        "ChatMessage": LegacyChatMessage,
    }[name]


def is_base_generator(value: Any) -> bool:
    """``isinstance(value, BaseGenerator)`` without importing any-llm.

    A new-path generator cannot exist until ``_v2`` has been imported.
    """
    if isinstance(value, LegacyBaseGenerator):
        return True
    new_path = sys.modules.get(_NEW_PATH_MODULE)
    return new_path is not None and isinstance(value, new_path.LLMGenerator)


class _LazyUnion:
    """Pydantic field type for ``legacy | any-llm`` that defers importing any-llm.

    A new-path instance cannot exist before ``giskard.agents._v2`` is imported,
    and a payload only needs it when the legacy types reject it. So legacy
    validates first and the full union (which imports any-llm) is the fallback.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        name = self._name

        def validate(value: Any) -> Any:
            if _NEW_PATH_MODULE not in sys.modules:
                try:
                    return _legacy_adapter(name).validate_python(value)
                except PydanticValidationError:
                    if find_spec("any_llm") is None:
                        raise
            return _full_adapter(name).validate_python(value)

        return core_schema.no_info_plain_validator_function(validate)

    def __get_pydantic_json_schema__(
        self, _core: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        # Fixed schema: the validator above is a plain function pydantic cannot
        # render, and delegating would import any-llm (absent without the extra).
        return {
            "type": "object",
            "description": "Serialized value, discriminated by `kind`.",
        }


if TYPE_CHECKING:
    ChatField = Chat
    BaseGeneratorField = BaseGenerator
    ChatMessageField = ChatMessage
else:
    # Importing this module must not import any-llm, so fields cannot name the
    # unions; they use these lazily validated stand-ins instead.
    ChatField = Annotated[Any, _LazyUnion("Chat")]
    BaseGeneratorField = Annotated[Any, _LazyUnion("BaseGenerator")]
    ChatMessageField = Annotated[Any, _LazyUnion("ChatMessage")]


def __getattr__(name: str) -> Any:
    if name not in ("Chat", "BaseGenerator", "ChatMessage"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    legacy = _legacy(name)
    value: Any = legacy
    if find_spec("any_llm") is not None:
        from ._v2 import Chat as NewChat
        from ._v2.chat import Message
        from ._v2.generator import BaseLLMGenerator

        value = (
            legacy
            | {
                "Chat": NewChat,
                "BaseGenerator": BaseLLMGenerator,
                "ChatMessage": Message.__value__,
            }[name]
        )
    globals()[name] = value
    return value
