"""``key_or_expr`` (messages) and ``provided_or_resolve`` (values) share one order."""

from itertools import product

import pytest
from giskard.checks import Interaction, Trace
from giskard.checks.core.extraction import key_or_expr, provided_or_resolve
from pydantic.experimental.missing_sentinel import MISSING

# Each selector points at a distinct value, so the value reveals which one won.
EXPR, KEY, DEFAULT = "trace.last.inputs", "trace.last.outputs", "trace.last.metadata.d"
VALUE_AT = {EXPR: "E", KEY: "K", DEFAULT: "D"}


@pytest.mark.parametrize(
    ("expr", "key", "default"),
    [
        c
        for c in product((EXPR, MISSING), (KEY, MISSING), (DEFAULT, MISSING))
        if any(s is not MISSING for s in c)
    ],
)
async def test_reported_selector_is_the_one_that_was_resolved(expr, key, default):
    trace = await Trace.from_interactions(
        Interaction(inputs="E", outputs="K", metadata={"d": "D"})
    )

    resolved = provided_or_resolve(trace, key=key, expr=expr, default=default)

    assert resolved == VALUE_AT[key_or_expr(key, expr, default)]


def test_no_selector_at_all_is_the_empty_string():
    # Documented contract: the value was supplied directly (or nothing is set).
    assert key_or_expr(MISSING, MISSING, MISSING) == ""
