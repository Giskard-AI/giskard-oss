"""Instantiating the giskard-llm generator warns once per process."""

import warnings

import pytest
from giskard.agents.generators import GiskardLLMGenerator, giskard_llm_generator


@pytest.fixture(autouse=True)
def _reset_flag(monkeypatch):
    monkeypatch.setattr(giskard_llm_generator, "_warned", False)


def test_instantiation_warns_once_with_replacement_and_removal():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    text = str(dep[0].message)
    for needle in (
        "any_llm",
        "giskard-agents[any-llm]",
        "the next major release",
        "docs/support-policy.md",
    ):
        assert needle in text


def test_deserialization_warns_too():
    with pytest.warns(DeprecationWarning, match="any_llm"):
        GiskardLLMGenerator.model_validate({"model": "openai/gpt-4.1-nano"})
