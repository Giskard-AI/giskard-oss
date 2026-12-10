"""Legacy-path deprecation warnings: once per trigger, never on import or names."""

import subprocess
import sys
import warnings

import pytest
from giskard.agents.generators import GiskardLLMGenerator, _deprecation


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(_deprecation, "_warned", set())


def test_construction_warns_once_naming_replacement():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    assert "any_llm" in str(dep[0].message)
    assert "giskard-agents[any-llm]" in str(dep[0].message)


def test_import_and_legacy_names_are_silent():
    code = (
        "import giskard.agents, giskard.agents.compat as c\n"
        "from giskard.agents import generators as g\n"
        "g.Generator, g.LegacyGenerator, g.LegacyBaseGenerator, c.BaseGenerator, c.Chat"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DeprecationWarning" not in proc.stderr
