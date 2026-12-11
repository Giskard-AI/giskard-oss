"""Explicit ``*_key`` use warns once per field; defaults and ``*_expr`` never do."""

import warnings
from typing import Any

import pytest
from giskard.checks import (
    Check,
    CheckResult,
    Equals,
    StringMatching,
    Toxicity,
    Trace,
)
from giskard.checks.core import _deprecation


@pytest.fixture(autouse=True)
def _fresh_dedupe():
    _deprecation._warned.clear()
    yield
    _deprecation._warned.clear()


def test_explicit_key_warns_naming_the_expr_replacement():
    with pytest.warns(DeprecationWarning, match=r"target_key.*target_expr") as rec:
        Equals(expected_value=1, target_key="trace.last.outputs")
    assert "next major release" in str(rec[0].message)
    assert rec[0].filename == __file__  # points at the caller, not pydantic


def test_loaded_dump_with_explicit_key_warns():
    dump = {"kind": "equals", "expected_value": 1, "target_key": "trace.last.outputs"}
    with pytest.warns(DeprecationWarning, match="target_key"):
        Equals.model_validate(dump)


def test_defaults_and_expr_never_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Equals(expected_value=1)
        Equals(expected_value=1, target_expr="trace.last.outputs")
        Equals.model_validate(Equals(expected_value=1).model_dump(mode="json"))


def test_one_warning_per_field_name_per_process():
    with pytest.warns(DeprecationWarning) as rec:
        Equals(expected_value=1, target_key="trace.last.outputs")
        Toxicity(target_key="trace.last.outputs")  # same field name: deduped
        StringMatching(keyword="a", target_key="trace.last.outputs")
        StringMatching(keyword="a", target_key="trace.last.outputs")
    assert len(rec) == 1
    with pytest.warns(DeprecationWarning, match="keyword_key"):
        StringMatching(keyword_key="trace.last.outputs")


def test_key_field_without_expr_sibling_is_left_alone():
    @Check.register("unrelated_bar_key_check")
    class BarCheck(Check[Any, Any, Trace[Any, Any]]):
        bar_key: str = "x"

        async def run(self, trace):
            return CheckResult.success()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BarCheck(bar_key="y")
