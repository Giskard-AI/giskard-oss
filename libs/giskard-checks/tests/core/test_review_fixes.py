"""Edge cases found in the PR #3045 QA pass."""

import subprocess
import sys
import warnings

import pytest
from giskard.checks import Check, Equals
from giskard.checks.core import _deprecation
from giskard.checks.core.expressions import _compile
from pydantic import ValidationError


@pytest.fixture(autouse=True)
def _fresh_dedupe():
    _deprecation._warned.clear()
    yield
    _deprecation._warned.clear()


def test_deeply_nested_expression_is_a_validation_error():
    with pytest.raises(ValidationError):
        Equals(expected_value=1, target_expr="trace" + "[0]" * 200)


def test_loading_a_dump_with_key_warns_at_the_caller():
    dump = {"kind": "equals", "expected_value": 1, "target_key": "trace.last.outputs"}
    with pytest.warns(DeprecationWarning) as rec:
        Check.model_validate(dump)
    assert rec[0].filename == __file__


def test_loading_warns_visibly_in_a_plain_script():
    # Python's default filter only shows DeprecationWarning attributed to __main__.
    code = (
        "from giskard.checks import Check\n"
        "Check.model_validate({'kind':'equals','expected_value':1,"
        "'target_key':'trace.last.outputs'})\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "DeprecationWarning" in out.stderr


def test_warning_as_error_raises_every_time():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        for _ in range(2):
            with pytest.raises(DeprecationWarning):
                Equals(expected_value=1, target_key="trace.last.outputs")


def test_compile_cache_holds_many_distinct_expressions():
    _compile.cache_clear()
    exprs = [f"trace.last.outputs.f{i}" for i in range(300)]
    for e in exprs * 2:
        _compile(e)
    assert _compile.cache_info().hits == 300


def test_non_utf8_bytes_in_details_do_not_raise():
    from giskard.checks.judges.base import serializable_inputs

    assert isinstance(serializable_inputs({"context": b"\xff\x00"})["context"], str)
    assert serializable_inputs({"context": b"ok"})["context"] == "ok"


def test_dict_method_name_error_points_at_bracket_form():
    from giskard.checks import Interaction, Trace
    from giskard.checks.core.expressions import ExpressionError, evaluate

    trace = Trace(interactions=[Interaction(inputs="q", outputs={"items": 5})])
    with pytest.raises(ExpressionError, match=r"\['items'\]"):
        evaluate(trace, "trace.last.outputs.items")
