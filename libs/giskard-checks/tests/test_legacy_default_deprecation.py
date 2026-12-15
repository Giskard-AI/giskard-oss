"""First use of the legacy default generator warns once; explicit opt-ins do not."""

import subprocess
import sys
import warnings

import pytest
from giskard.checks import settings


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(settings, "_warned_legacy_default", False)
    monkeypatch.setattr(settings, "_default_generator", None)
    monkeypatch.delenv("GISKARD_CHECKS_GENERATOR_BACKEND", raising=False)


def _dep(caught):
    return [w for w in caught if issubclass(w.category, FutureWarning)]


def test_legacy_default_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.get_default_generator()
        settings.get_default_generator()
    assert len(_dep(caught)) == 1  # no second "GiskardLLMGenerator" warning
    assert "default generator" in str(_dep(caught)[0].message)
    assert "any-llm" in str(_dep(caught)[0].message)


def test_env_chosen_legacy_backend_does_not_warn(monkeypatch):
    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", "legacy")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.get_default_generator()
    assert not [w for w in _dep(caught) if "default generator" in str(w.message)]


def test_explicit_legacy_backend_does_not_warn_about_default():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.set_default_generator("openai/gpt-4o-mini", backend="legacy")
        settings.get_default_generator()
    assert not [w for w in _dep(caught) if "default generator" in str(w.message)]


def test_set_default_generator_with_model_string_warns_about_legacy_default(
    monkeypatch,
):
    # The documented setup: no backend, no env var -> silently legacy forever.
    monkeypatch.setattr(settings, "_default_backend", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.set_default_generator("openai/gpt-4o-mini")
        settings.get_default_generator()
    assert len(_dep(caught)) == 1
    assert "default generator" in str(_dep(caught)[0].message)


def test_warning_visible_under_default_filters():
    stderr = subprocess.run(
        [
            sys.executable,
            "-c",
            "from giskard.checks import get_default_generator; get_default_generator()",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={k: v for k, v in __import__("os").environ.items() if "BACKEND" not in k},
    ).stderr
    assert "default generator backend" in stderr
