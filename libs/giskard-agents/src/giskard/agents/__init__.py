from importlib import import_module
from typing import TYPE_CHECKING, Any

from giskard.core.utils import get_lib_version

if TYPE_CHECKING:
    from ._v2 import LLMGenerator
    from .chat import Chat, LegacyChat
    from .context import RunContext
    from .embeddings import BaseEmbeddingModel, EmbeddingModel
    from .errors import (
        Error,
        ModelRefusalError,
        UnusableAnswerError,
        WorkflowError,
        is_provider_block,
        is_transient_error,
    )
    from .generators import (
        BaseGenerator,
        GenerationParams,
        Generator,
        LegacyBaseGenerator,
        LegacyGenerator,
    )
    from .som import BaseSOM, SOMResponse, resolve_som
    from .templates import (
        MessageTemplate,
        TemplateValidationError,
        add_prompts_path,
        get_prompts_manager,
        remove_prompts_path,
        set_default_prompts_path,
        set_template_policy,
        strict_templates,
        validate_template,
    )
    from .tools import Tool, tool
    from .workflow import ChatWorkflow, ErrorPolicy, StepType, TemplateReference

_LAZY: dict[str, str] = {
    "LLMGenerator": "._v2",
    "Chat": ".chat",
    "LegacyChat": ".chat",
    "RunContext": ".context",
    "BaseEmbeddingModel": ".embeddings",
    "EmbeddingModel": ".embeddings",
    "Error": ".errors",
    "ModelRefusalError": ".errors",
    "UnusableAnswerError": ".errors",
    "WorkflowError": ".errors",
    "is_provider_block": ".errors",
    "is_transient_error": ".errors",
    "BaseGenerator": ".generators",
    "GenerationParams": ".generators",
    "Generator": ".generators",
    "LegacyBaseGenerator": ".generators",
    "LegacyGenerator": ".generators",
    "BaseSOM": ".som",
    "SOMResponse": ".som",
    "resolve_som": ".som",
    "MessageTemplate": ".templates",
    "add_prompts_path": ".templates",
    "get_prompts_manager": ".templates",
    "remove_prompts_path": ".templates",
    "set_default_prompts_path": ".templates",
    "set_template_policy": ".templates",
    "strict_templates": ".templates",
    "TemplateValidationError": ".templates",
    "validate_template": ".templates",
    "Tool": ".tools",
    "tool": ".tools",
    "ChatWorkflow": ".workflow",
    "ErrorPolicy": ".workflow",
    "StepType": ".workflow",
    "TemplateReference": ".workflow",
}

# Submodules reachable as attributes: every export's module, plus ``pipeline``.
_SUBMODULES = frozenset(
    {module[1:] for module in _LAZY.values()} | {"pipeline", "compat"}
)

__version__ = get_lib_version("giskard-agents")

__all__ = [
    "__version__",
    "Generator",
    "BaseGenerator",
    "GenerationParams",
    "BaseSOM",
    "SOMResponse",
    "resolve_som",
    "ChatWorkflow",
    "TemplateReference",
    "Chat",
    "LegacyChat",
    "LegacyBaseGenerator",
    "LegacyGenerator",
    "LLMGenerator",
    "Tool",
    "tool",
    "MessageTemplate",
    "set_default_prompts_path",
    "add_prompts_path",
    "remove_prompts_path",
    "get_prompts_manager",
    "set_template_policy",
    "strict_templates",
    "TemplateValidationError",
    "validate_template",
    "RunContext",
    "ErrorPolicy",
    "WorkflowError",
    "ModelRefusalError",
    "UnusableAnswerError",
    "is_provider_block",
    "is_transient_error",
    "Error",
    "BaseEmbeddingModel",
    "EmbeddingModel",
    "StepType",
]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
