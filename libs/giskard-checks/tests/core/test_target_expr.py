"""``target_expr`` selects the subject of a check with a trace expression."""

import pytest
from giskard.checks import CheckStatus, Interaction, JsonValid, Trace
from giskard.checks.core.expressions import ExpressionError
from giskard.checks.core.extraction import NoMatch


async def _trace(*outputs: object) -> Trace:  # pyright: ignore[reportMissingTypeArgument]
    return await Trace.from_interactions(
        *(Interaction(inputs="q", outputs=o) for o in outputs)
    )


async def test_target_expr_passes_and_fails_against_a_real_trace() -> None:
    trace = await _trace("not json", '{"a": 1}')

    ok = await JsonValid(target_expr="trace.last.outputs").run(trace)
    ko = await JsonValid(target_expr="trace.interactions[0].outputs").run(trace)

    assert ok.status == CheckStatus.PASS
    assert ko.status == CheckStatus.FAIL


async def test_target_expr_reads_one_session_of_a_multi_session_trace() -> None:
    trace = await Trace.from_interactions(
        Interaction(inputs="q", outputs='{"a": 1}', session="x"),
        Interaction(inputs="q", outputs="not json", session="y"),
    )

    on_x = await JsonValid(target_expr="trace.sessions['x'].last.outputs").run(trace)
    on_y = await JsonValid(target_expr="trace.sessions['y'].last.outputs").run(trace)

    assert on_x.status == CheckStatus.PASS
    assert on_y.status == CheckStatus.FAIL


@pytest.mark.parametrize(
    "source",
    [
        "trace.last.",  # bad syntax
        "trace.last.outputs " + "+ trace.last.outputs " * 100,  # over-long
        "{{ trace.last.outputs }}",
        "{% if true %}trace.last.outputs{% endif %}",
    ],
    ids=["syntax", "too-long", "output-tag", "statement-tag"],
)
def test_invalid_target_expr_is_rejected_at_construction(source: str) -> None:
    with pytest.raises(ValueError):
        JsonValid(target_expr=source)


@pytest.mark.parametrize(
    "source",
    [
        "trace.last.nope",
        "trace.last.metadata.nope.deeper",
        "trace.interactions[5].outputs",
        "trace.sessions['missing'].last.outputs",
    ],
)
async def test_missing_value_is_no_match(source: str) -> None:
    trace = await _trace('{"a": 1}')

    result = await JsonValid(target_expr=source).run(trace)

    assert result.status == CheckStatus.ERROR
    assert result.message == f"No value found for selector '{source}'."


async def test_real_none_is_not_missing() -> None:
    trace = await _trace(None)

    result = await JsonValid(target_expr="trace.last.outputs", parse=False).run(trace)

    assert result.status == CheckStatus.PASS
    assert result.details["value"] is None
    assert not isinstance(result.details["value"], NoMatch)


@pytest.mark.parametrize(
    "source",
    ["trace.last.outputs + 1", "1 / 0", "trace.last.outputs | int | abs / 0"],
)
async def test_run_time_failure_is_an_expression_error_with_its_cause(
    source: str,
) -> None:
    trace = await _trace('{"a": 1}')

    with pytest.raises(ExpressionError, match="trace.last.outputs|1 / 0") as info:
        await JsonValid(target_expr=source).run(trace)

    assert isinstance(info.value, ValueError)
    assert isinstance(info.value.__cause__, (TypeError, ZeroDivisionError))


def test_target_expr_round_trips_as_a_plain_string() -> None:
    check = JsonValid(target_expr="trace.sessions['x'].last.outputs")

    dumped = check.model_dump(mode="json")

    assert dumped["target_expr"] == "trace.sessions['x'].last.outputs"
    assert JsonValid.model_validate(dumped) == check
    assert JsonValid.model_validate_json(check.model_dump_json()) == check


def test_target_expr_is_omitted_from_the_dump_when_unset() -> None:
    assert "target_expr" not in JsonValid().model_dump(mode="json")


@pytest.mark.parametrize(
    "source",
    ["trace.last.model_dump", "trace.last.__class__", "trace.interactions.append"],
)
async def test_blocked_access_is_an_error_not_a_missing_value(source: str) -> None:
    trace = await _trace('{"a": 1}')

    with pytest.raises(ExpressionError):
        await JsonValid(target_expr=source).run(trace)
