"""NaN has no ordering, so ordering checks must reach no verdict (ERROR)."""

import pytest
from giskard.checks import (
    CheckStatus,
    GreaterThan,
    GreaterThanEquals,
    Interaction,
    LessThan,
    LessThanEquals,
    Not,
    Trace,
)

NAN = float("nan")
ORDERING = [LessThan, LessThanEquals, GreaterThan, GreaterThanEquals]


def _trace(outputs):
    return Trace(interactions=[Interaction(inputs="q", outputs=outputs)])


@pytest.mark.parametrize("check_type", ORDERING)
@pytest.mark.parametrize(("actual", "expected"), [(NAN, 0.8), (0.9, NAN)])
async def test_nan_operand_errors_directly_and_under_not(check_type, actual, expected):
    check = check_type(expected_value=expected)
    result = await check.run(_trace(actual))
    assert result.status == CheckStatus.ERROR
    assert "NaN" in (result.message or "")
    assert (await Not(check=check).run(_trace(actual))).status == CheckStatus.ERROR


@pytest.mark.parametrize("check_type", ORDERING)
@pytest.mark.parametrize("match", ["any", "all", "none"])
async def test_nan_item_errors_in_match_modes(check_type, match):
    check = check_type(expected_value=0.8, match=match)
    result = await check.run(_trace([0.1, NAN]))
    assert result.status == CheckStatus.ERROR
    assert "NaN" in (result.message or "")


async def test_infinity_is_still_ordered():
    result = await GreaterThan(expected_value=0.8).run(_trace(float("inf")))
    assert result.status == CheckStatus.PASS


@pytest.mark.parametrize("check_type", ORDERING)
@pytest.mark.parametrize("actual_is_large", [True, False])
async def test_integer_beyond_float_range_is_still_ordered(check_type, actual_is_large):
    actual, expected = (10**400, 0.8) if actual_is_large else (0.8, 10**400)
    is_greater_check = check_type in (GreaterThan, GreaterThanEquals)
    passes = is_greater_check == actual_is_large
    check = check_type(expected_value=expected)

    result = await check.run(_trace(actual))
    inverted = await Not(check=check).run(_trace(actual))

    assert result.status == (CheckStatus.PASS if passes else CheckStatus.FAIL)
    assert inverted.status == (CheckStatus.FAIL if passes else CheckStatus.PASS)
