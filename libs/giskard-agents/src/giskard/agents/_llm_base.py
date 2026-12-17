"""Base of any-llm-path generators, kept free of any-llm imports.

``ChatWorkflow`` only needs this class's identity to pick the chat path, and
importing ``giskard.agents._v2`` would load the any-llm SDK (~1 s) on the first
legacy run. Hence it lives outside that package.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from giskard.core import Discriminated, discriminated_base

from .generators._types import GenerationParams

if TYPE_CHECKING:
    from any_llm.types.completion import ChatCompletion

    from ._v2.chat import Message


@discriminated_base
class BaseLLMGenerator(Discriminated, ABC):
    """Abstract base of any-llm-path generators, separate from the legacy ``BaseGenerator``.

    Kinds share the one global registry, so a legacy kind never resolves here and
    loading never migrates a legacy config to the new path.
    """

    @abstractmethod
    async def complete(
        self,
        messages: "Sequence[Message]",
        params: GenerationParams | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "ChatCompletion": ...
