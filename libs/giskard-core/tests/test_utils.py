import warnings

import pytest
from giskard.core.utils import is_true_env_str, warn_once


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("false", False),
        ("maybe", False),
        ("1", True),
        (" true ", True),
        ("YES", True),
    ],
)
def test_is_true_env_str(value, expected):
    assert is_true_env_str(value) is expected


def test_warn_once_emits_once_per_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("giskard.core.utils._warned", set())
    with pytest.warns(FutureWarning, match="hello"):
        warn_once("k", "hello")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_once("k", "hello")
    with pytest.warns(FutureWarning, match="other"):
        warn_once("k2", "other")
