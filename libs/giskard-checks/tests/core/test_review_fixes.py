"""Edge cases found in the PR #3045 QA pass."""

import asyncio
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


async def _groundedness_status(trace):
    from giskard.checks import Groundedness

    from ..testing_utils import MockJudgeGenerator

    check = Groundedness(generator=MockJudgeGenerator(passed=True, reason="ok"))
    return (await check.run(trace)).status.value


async def test_judge_survives_non_utf8_bytes_in_metadata():
    from giskard.checks import Interaction, Trace

    trace = Trace(
        interactions=[
            Interaction(
                inputs="q",
                outputs="a",
                metadata={"context": "c", "blob": b"\xff\x00"},
            )
        ]
    )
    assert await _groundedness_status(trace) == "pass"


async def test_judge_survives_non_utf8_bytes_as_outputs():
    from giskard.checks import Interaction, Trace

    trace = Trace(
        interactions=[
            Interaction(inputs="q", outputs=b"\xff\x00", metadata={"context": "c"})
        ]
    )
    assert await _groundedness_status(trace) == "pass"


class _RL(list[int]):
    def __init__(self, x, y):
        super().__init__([x, y])


@pytest.mark.parametrize(
    "outputs, expected",
    [
        ({"a": 1}.keys(), {"a"}),
        ({"a": 1}.items(), {("a", 1)}),
        (_RL(1, 2), [1, 2]),
    ],
    ids=["dict_keys", "dict_items", "list-subclass"],
)
def test_odd_containers_still_compare(outputs, expected):
    from giskard.checks import Interaction, Trace

    trace = Trace(interactions=[Interaction(inputs="q", outputs=outputs)])
    result = asyncio.run(Equals(expected_value=expected).run(trace))
    assert result.status.value == "pass", result.message


def test_one_warning_per_field_under_threads():
    import sys
    import threading

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        for _ in range(15):
            _deprecation._warned.clear()
            barrier = threading.Barrier(8)

            def build():
                barrier.wait()
                Equals(expected_value=1, target_key="trace.last.outputs")

            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                threads = [threading.Thread(target=build) for _ in range(8)]
                [t.start() for t in threads]
                [t.join() for t in threads]
            assert len(rec) == 1
    finally:
        sys.setswitchinterval(old)


def test_dunder_access_error_has_no_misleading_bracket_hint():
    from giskard.checks import Interaction, Trace
    from giskard.checks.core.expressions import ExpressionError, evaluate

    trace = Trace(interactions=[Interaction(inputs="q", outputs={"a": 1})])
    with pytest.raises(ExpressionError) as err:
        evaluate(trace, "trace.last.outputs.__class__")
    assert "['__class__']" not in str(err.value)
