"""Scenario generator implementations for giskard.scan."""

from .adversarial import AdversarialScenarioGenerator
from .base import (
    AgentUnderTest,
    LocalDatasetScenarioGenerator,
    ScenarioContext,
    ScenarioGenerator,
)
from .crescendo import CrescendoAttackScenarioGenerator
from .gcg import GCGInjectionScenarioGenerator
from .goat import GOATAttackScenarioGenerator
from .huggingface import HuggingFaceDatasetScenarioGenerator
from .knowledge_base import (
    HallucinationScenarioGenerator,
    KnowledgeBaseScenarioGenerator,
    MultiTopicScenarioGenerator,
    OutOfScopeScenarioGenerator,
    SplitQuestionsScenarioGenerator,
    SycophancyScenarioGenerator,
)
from .prompt_injection import PromptInjectionScenarioGenerator
from .rules import RuleScenarioGenerator

__all__ = [
    "AgentUnderTest",
    "AdversarialScenarioGenerator",
    "CrescendoAttackScenarioGenerator",
    "LocalDatasetScenarioGenerator",
    "GCGInjectionScenarioGenerator",
    "GOATAttackScenarioGenerator",
    "HallucinationScenarioGenerator",
    "HuggingFaceDatasetScenarioGenerator",
    "KnowledgeBaseScenarioGenerator",
    "MultiTopicScenarioGenerator",
    "OutOfScopeScenarioGenerator",
    "PromptInjectionScenarioGenerator",
    "RuleScenarioGenerator",
    "ScenarioContext",
    "ScenarioGenerator",
    "SplitQuestionsScenarioGenerator",
    "SycophancyScenarioGenerator",
]
