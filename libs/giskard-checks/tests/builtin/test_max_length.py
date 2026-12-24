"""Tests for the MaxLength check."""

import json

import giskard.checks as checks
import pytest
from giskard.checks import Check, CheckStatus, Interaction, MaxLength, Trace
from giskard.checks.builtin import MaxLength as builtin_max_length


@pytest.mark.parametrize(
    ("output", "threshold", "expected_status"),
    [
        ("abcd", 4, CheckStatus.PASS),
        ("abc", 4, CheckStatus.PASS),
        ("abcde", 4, CheckStatus.FAIL),
    ],
)
async def test_passes_at_or_below_threshold_and_fails_above(
    output: str, threshold: int, expected_status: CheckStatus
) -> None:
    check = MaxLength(threshold=threshold)
    trace = await Trace.from_interactions(Interaction(inputs="reply", outputs=output))

    result = await check.run(trace)

    assert result.status == expected_status


async def test_non_string_output_is_an_error() -> None:
    check = MaxLength(threshold=4)
    trace = await Trace.from_interactions(
        Interaction(inputs="reply", outputs={"text": "abcd"})
    )

    result = await check.run(trace)

    assert result.status == CheckStatus.ERROR
    assert result.details == {
        "target_key": "trace.last.outputs",
        "value_type": "dict",
        "threshold": 4,
    }


async def test_non_string_error_omits_a_large_raw_value() -> None:
    """A non-string payload stays out of the error, however large it is."""
    blob = "x" * 8000
    check = MaxLength(threshold=4)
    trace = await Trace.from_interactions(
        Interaction(inputs="reply", outputs={"blob": blob})
    )

    result = await check.run(trace)

    assert result.status == CheckStatus.ERROR
    assert "value" not in result.details
    assert blob not in result.model_dump_json()
    assert blob not in (result.message or "")


async def test_target_key_reads_the_selected_output() -> None:
    check = MaxLength(threshold=4, target_key="trace.last.outputs.text")
    trace = await Trace.from_interactions(
        Interaction(
            inputs="reply",
            outputs={"text": "abcd", "extra": "longer than the threshold"},
        )
    )

    result = await check.run(trace)

    assert result.status == CheckStatus.PASS


def test_threshold_survives_json_round_trip() -> None:
    check = MaxLength(threshold=4000)

    payload = json.loads(check.model_dump_json())
    restored = Check.model_validate_json(check.model_dump_json())

    assert payload["threshold"] == 4000
    assert isinstance(restored, MaxLength)
    assert restored.threshold == 4000


def test_max_length_is_exported_with_builtin_checks() -> None:
    assert checks.MaxLength is builtin_max_length
    assert checks.MaxLength is MaxLength
    assert "MaxLength" in checks.__all__
    assert "MaxLength" in checks.builtin.__all__
