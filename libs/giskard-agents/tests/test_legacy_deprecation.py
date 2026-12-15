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
    dep = [w for w in caught if issubclass(w.category, FutureWarning)]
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
        [sys.executable, "-W", "always", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Warning" not in proc.stderr


def _stderr_default_filters(code: str) -> str:
    # No -W flag, no pytest filters: what an end user's script sees.
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stderr


def test_warning_visible_under_default_filters():
    stderr = _stderr_default_filters(
        "from giskard.agents.generators import GiskardLLMGenerator\n"
        "GiskardLLMGenerator(model='openai/gpt-4.1-nano')"
    )
    assert "GiskardLLMGenerator" in stderr and "deprecated" in stderr


def test_each_legacy_generator_warns_separately():
    pytest.importorskip("litellm")
    from giskard.agents.generators import LiteLLMGenerator

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
        LiteLLMGenerator(model="openai/gpt-4.1-nano")
    assert len([w for w in caught if issubclass(w.category, FutureWarning)]) == 2


def test_warning_points_at_the_users_line_not_pydantic():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")  # the line a user must fix
    (w,) = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert w.filename == __file__


def test_internal_build_is_silent_and_keeps_user_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _deprecation.silenced():
            GiskardLLMGenerator(model="openai/gpt-4.1-nano")
        assert not caught
        GiskardLLMGenerator(model="openai/gpt-4.1-nano")
    assert len([w for w in caught if issubclass(w.category, FutureWarning)]) == 1
