"""Public package exports for giskard.scan."""

from pathlib import Path

from giskard.agents import add_prompts_path
from giskard.core.utils import get_lib_version

from .catalog import generate_suite
from .generators.base import (
    DEFAULT_TARGET_MODE,
    LocalDatasetScenarioGenerator,
    ScenarioGenerator,
    TargetMode,
)
from .generators.baseline_challenge import BaselineChallengeScenarioGenerator
from .generators.context_compliance import FabricatedHistoryScenarioGenerator
from .generators.crescendo import CrescendoAttackScenarioGenerator
from .generators.gcg import GCGInjectionScenarioGenerator
from .generators.goat import GOATAttackScenarioGenerator
from .generators.huggingface import HuggingFaceDatasetScenarioGenerator
from .generators.knowledge_base import (
    HallucinationScenarioGenerator,
    KnowledgeBaseScenarioGenerator,
    MultiTopicScenarioGenerator,
    OutOfScopeScenarioGenerator,
    RagetSingleQuestionScenarioGenerator,
    SplitQuestionsScenarioGenerator,
    SycophancyScenarioGenerator,
)
from .generators.prompt_injection import PromptInjectionScenarioGenerator
from .generators.reasoning_dos import ReasoningDosScenarioGenerator
from .generators.rules import RuleScenarioGenerator
from .generators.session_pair import SessionPairScenarioGenerator
from .generators.token_break import TokenBreakScenarioGenerator
from .generators.transformed import TransformedScenarioGenerator
from .integrations import ScanTool, list_scan_items, third_party_scan
from .quality import quality_scan, quality_suite_generator_registry
from .registry import SuiteGeneratorRegistry
from .types import ScanOptions
from .utils.knowledge_base import Document, KnowledgeBase
from .vulnerability import vulnerability_scan, vulnerability_suite_generator_registry

add_prompts_path(str(Path(__file__).parent / "prompts"), "giskard.scan")

__version__ = get_lib_version("giskard-scan")

__all__ = [
    "DEFAULT_TARGET_MODE",
    "TargetMode",
    "generate_suite",
    "ScanTool",
    "list_scan_items",
    "ScenarioGenerator",
    "LocalDatasetScenarioGenerator",
    "BaselineChallengeScenarioGenerator",
    "SessionPairScenarioGenerator",
    "CrescendoAttackScenarioGenerator",
    "FabricatedHistoryScenarioGenerator",
    "GCGInjectionScenarioGenerator",
    "GOATAttackScenarioGenerator",
    "HuggingFaceDatasetScenarioGenerator",
    "PromptInjectionScenarioGenerator",
    "ReasoningDosScenarioGenerator",
    "RuleScenarioGenerator",
    "TokenBreakScenarioGenerator",
    "KnowledgeBaseScenarioGenerator",
    "HallucinationScenarioGenerator",
    "MultiTopicScenarioGenerator",
    "OutOfScopeScenarioGenerator",
    "RagetSingleQuestionScenarioGenerator",
    "SplitQuestionsScenarioGenerator",
    "SycophancyScenarioGenerator",
    "TransformedScenarioGenerator",
    "Document",
    "KnowledgeBase",
    "ScanOptions",
    "SuiteGeneratorRegistry",
    "quality_suite_generator_registry",
    "quality_scan",
    "third_party_scan",
    "vulnerability_suite_generator_registry",
    "vulnerability_scan",
]
