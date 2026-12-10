"""First use of the legacy default generator warns once; explicit opt-ins do not."""

import warnings

import pytest
from giskard.checks import settings


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(settings, "_warned_legacy_default", False)
    monkeypatch.setattr(settings, "_default_generator", None)
    monkeypatch.delenv(settings.GENERATOR_BACKEND_ENV_VAR, raising=False)


def _dep(caught):
    return [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_legacy_default_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.get_default_generator()
        settings.get_default_generator()
    msgs = [
        str(w.message) for w in _dep(caught) if "default generator" in str(w.message)
    ]
    assert len(msgs) == 1
    assert "any-llm" in msgs[0]


def test_explicit_legacy_backend_does_not_warn_about_default():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        settings.set_default_generator("openai/gpt-4o-mini", backend="legacy")
        settings.get_default_generator()
    assert not [w for w in _dep(caught) if "default generator" in str(w.message)]
