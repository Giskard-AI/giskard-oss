"""Public package exports for giskard.checks."""

from pathlib import Path

from giskard.agents import add_prompts_path
from giskard.core.utils import get_lib_version
from giskard.core.welcome import maybe_show_welcome

from . import builtin, judges
from .builtin import (
    AllOf,
    AnyOf,
    Equals,
    FnCheck,
    GreaterThan,
    GreaterThanEquals,
    JsonValid,
    LessThan,
    LessThanEquals,
    MaxLength,
    Not,
    NotEquals,
    Readability,
    RegexMatching,
    RegoPolicy,
    Require,
    SemanticSimilarity,
    StringMatching,
    from_fn,
)
from .core import (
    DURATION_MS_KEY,
    BaseJudge,
    Check,
    CheckResult,
    CheckStatus,
    GroupedSuiteResult,
    GroupStats,
    InputGenerationException,
    InputGenerationRefused,
    InputTransform,
    Interact,
    Interaction,
    InteractionGenerationError,
    InteractionSpec,
    LLMChatJudge,
    Metric,
    RecordableInputError,
    Scenario,
    ScenarioResult,
    ScenarioStatus,
    SOMJudge,
    Step,
    StrInputTemplate,
    SuiteResult,
    Target,
    TestCase,
    TestCaseError,
    TestCaseResult,
    TestCaseStatus,
    Trace,
    TransformedInput,
    UnavailableCheckWarning,
    UnavailableHubCheck,
    is_recordable_error,
    resolve,
)
from .core.interaction import selectable
from .core.mixin import WithEmbeddingMixin, WithGeneratorMixin, WithJudgeMixin
from .generators.base import BaseLLMGenerator, LLMGenerator
from .generators.dataset import DatasetInputGenerator
from .generators.target_input_adapter import TargetInputAdapter
from .generators.user import UserSimulator
from .judges import (
    AnswerRelevance,
    BaseLLMCheck,
    Conformity,
    Contradiction,
    Groundedness,
    LLMCheckResult,
    LLMJudge,
    Toxicity,
)
from .scenarios.runner import ScenarioRunner
from .scenarios.suite import Suite
from .settings import (
    get_default_embedding_model,
    get_default_generator,
    get_default_judge,
    get_settings,
    set_default_embedding_model,
    set_default_generator,
    set_default_judge,
)
from .testing import WithSpy
from .testing.runner import TestCaseRunner

__version__ = get_lib_version("giskard-checks")

# Install rich.pretty for better REPL output unless disabled in settings.
if not get_settings().disable_rich_pretty:
    from rich.pretty import install

    install()

add_prompts_path(str(Path(__file__).parent / "prompts"), "giskard.checks")
maybe_show_welcome()


__all__ = [
    "__version__",
    # Modules
    "builtin",
    "judges",
    # Core classes
    "Check",
    "CheckResult",
    "CheckStatus",
    "GroupedSuiteResult",
    "GroupStats",
    "Metric",
    "Scenario",
    "ScenarioResult",
    "ScenarioStatus",
    "Step",
    "SuiteResult",
    "Target",
    "TestCase",
    "TestCaseError",
    "TestCaseResult",
    "TestCaseStatus",
    "Trace",
    "selectable",
    "resolve",
    "DURATION_MS_KEY",
    "Interact",
    "Interaction",
    "InteractionSpec",
    "WithGeneratorMixin",
    "WithJudgeMixin",
    "WithEmbeddingMixin",
    # Builtin and LLM-based checks
    "AnswerRelevance",
    "AllOf",
    "AnyOf",
    "Not",
    "Require",
    "BaseJudge",
    "BaseLLMCheck",
    "LLMCheckResult",
    "LLMChatJudge",
    "Conformity",
    "Contradiction",
    "Equals",
    "NotEquals",
    "LessThan",
    "LessThanEquals",
    "GreaterThan",
    "GreaterThanEquals",
    "FnCheck",
    "JsonValid",
    "MaxLength",
    "RegoPolicy",
    "from_fn",
    "Groundedness",
    "LLMJudge",
    "Readability",
    "SemanticSimilarity",
    "SOMJudge",
    "Toxicity",
    "StringMatching",
    "RegexMatching",
    "UnavailableHubCheck",
    # Exceptions
    "InputGenerationException",
    "InputGenerationRefused",
    "RecordableInputError",
    "is_recordable_error",
    "InteractionGenerationError",
    # Warnings
    "UnavailableCheckWarning",
    # LLM-based generators
    "BaseLLMGenerator",
    "LLMGenerator",
    # Generators
    "InputTransform",
    "StrInputTemplate",
    "TransformedInput",
    "DatasetInputGenerator",
    "TargetInputAdapter",
    "UserSimulator",
    # Testing
    "WithSpy",
    "TestCaseRunner",
    # Scenarios
    "Suite",
    "ScenarioRunner",
    # Settings
    "set_default_generator",
    "get_default_generator",
    "set_default_judge",
    "get_default_judge",
    "set_default_embedding_model",
    "get_default_embedding_model",
]
