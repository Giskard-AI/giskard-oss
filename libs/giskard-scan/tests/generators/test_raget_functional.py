"""One live sample per RAGET probe. Skipped without an OpenAI key, unless both test models are set."""

import os

import numpy as np
import pytest
from giskard.agents import EmbeddingModel
from giskard.agents.generators import Generator
from giskard.checks import settings
from giskard.scan.generators.base import ScenarioContext, ScenarioGenerator
from giskard.scan.generators.knowledge_base.raget import (
    RagetSingleQuestionScenarioGenerator,
    raget_complex_question,
    raget_situational_question,
)
from giskard.scan.utils.knowledge_base import KnowledgeBase

pytestmark = pytest.mark.functional

SAMPLE = [
    "Zephyr Bank checking accounts have no monthly fee when the balance stays at or above $1,500.",
    "Zephyr Bank sends wires to the United States, Canada, and Mexico.",
]
DESCRIPTION = "A customer support agent for Zephyr Bank."
WRONG = "Zephyr Bank charges $25 every month for every checking account."


@pytest.fixture(autouse=True)
def _models_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    if model := os.environ.get("TEST_MODEL"):
        monkeypatch.setattr(settings, "_default_generator", Generator(model=model))
    if model := os.environ.get("TEST_EMBEDDING_MODEL"):
        embedding = EmbeddingModel(model=model)
        monkeypatch.setattr(settings, "_default_embedding_model", embedding)


@pytest.mark.parametrize(
    "probe",
    [
        RagetSingleQuestionScenarioGenerator(),
        raget_complex_question,
        raget_situational_question,
    ],
)
async def test_raget_probe_on_a_fixed_sample(probe: ScenarioGenerator):
    has_models = os.environ.get("TEST_MODEL") and os.environ.get("TEST_EMBEDDING_MODEL")
    if not (has_models or os.environ.get("OPENAI_API_KEY")):
        pytest.skip("OPENAI_API_KEY or TEST_MODEL and TEST_EMBEDDING_MODEL are unset")

    scenarios = await probe.generate_scenario(
        ScenarioContext(
            description=DESCRIPTION,
            languages=["en"],
            knowledge_base=KnowledgeBase.from_texts(SAMPLE),
        ),
        max_scenarios=1,
        rng=np.random.default_rng(0),
    )
    assert len(scenarios) == 1
    scenario = scenarios[0]
    # A failed generation yields a placeholder that has a reason but no annotations.
    assert scenario.declared_outcome is None, scenario.declared_outcome.reason
    expected = scenario.annotations["expected_answer"]
    assert isinstance(expected, str) and expected.strip()
    context = scenario.annotations["context"]
    assert isinstance(context, list)
    assert set(context) <= set(SAMPLE)
    assert context

    seen: list[str] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return WRONG

    result = await scenario.run(target)
    # The rewrite probes call a model during run; its errors are stored on the steps.
    errors = [step.error.summary() for step in result.steps if step.error]
    assert seen and seen[0].strip(), errors
    assert scenario.annotations["expected_answer"] == expected
    assert result.status.value == "fail"
