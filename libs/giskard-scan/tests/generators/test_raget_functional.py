"""One live sample per RAGET probe. Skipped without an OpenAI key."""

import os

import numpy as np
import pytest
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


@pytest.mark.parametrize(
    "probe",
    [
        RagetSingleQuestionScenarioGenerator(),
        raget_complex_question,
        raget_situational_question,
    ],
)
async def test_raget_probe_on_a_fixed_sample(probe: ScenarioGenerator):
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is unset")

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
    assert seen and seen[0].strip()
    assert scenario.annotations["expected_answer"] == expected
    assert result.status.value in {"pass", "fail"}
