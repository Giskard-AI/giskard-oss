"""Sandbox hardening and error behaviour of trace expressions."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from giskard.agents.templates import set_template_policy
from giskard.checks import CheckStatus, Interaction, JsonValid, Scenario, Trace
from giskard.checks.core.expressions import ExpressionError
from giskard.checks.core.extraction import NoMatch


async def _trace(*outputs: object) -> Trace:  # pyright: ignore[reportMissingTypeArgument]
    return await Trace.from_interactions(
        *(Interaction(inputs="q", outputs=o) for o in outputs)
    )


@contextmanager
def _permissive_policy() -> Iterator[None]:
    set_template_policy("permissive")
    try:
        yield
    finally:
        set_template_policy("strict")


@pytest.mark.parametrize(
    "source",
    [
        "trace.model_dump()",
        "trace.session('x')",
        "trace.last.__class__",
        "trace.interactions.append(1)",
        "trace.interactions.clear()",
    ],
)
async def test_global_permissive_policy_does_not_loosen_the_sandbox(
    source: str,
) -> None:
    trace = await _trace("a")

    with _permissive_policy(), pytest.raises(ExpressionError, match="blocked"):
        await JsonValid(target_expr=source).run(trace)

    assert len(trace.interactions) == 1


async def test_blocked_access_message_names_the_reason() -> None:
    trace = await _trace("a")

    with pytest.raises(ExpressionError, match="^expression blocked: ") as info:
        await JsonValid(target_expr="trace.last.__class__").run(trace)

    assert info.value.__cause__ is not None


@pytest.mark.parametrize("source", ["range", "namespace", "trace.last.metadata['f']"])
async def test_callable_result_is_blocked(source: str) -> None:
    trace = await Trace.from_interactions(
        Interaction(inputs="q", outputs="a", metadata={"f": len})
    )

    with pytest.raises(ExpressionError, match="expression blocked: .*callable"):
        await JsonValid(target_expr=source).run(trace)


async def test_module_result_is_blocked() -> None:
    import json

    trace = await Trace.from_interactions(
        Interaction(inputs="q", outputs="a", metadata={"m": json})
    )

    with pytest.raises(ExpressionError, match="expression blocked: .*module"):
        await JsonValid(target_expr="trace.last.metadata['m']").run(trace)


async def test_undefined_result_is_no_match() -> None:
    trace = await _trace("a")

    result = await JsonValid(target_expr="trace.last.nope").run(trace)

    assert result.status == CheckStatus.ERROR
    assert result.details["value"] == repr(NoMatch(key="trace.last.nope"))


@pytest.mark.parametrize(
    "source",
    [
        "'a' * 100000000",
        "[0] * 1000000",
        "([0] * 1000) * 1000",
        "'%0300000000d' % 1",
        "7 ** 10000000",
        "(1000 * 'a' * 1000) + (1000 * 'a' * 1000)",
        "trace.last.outputs * 1000000",
    ],
)
async def test_size_caps_are_an_expression_error(source: str) -> None:
    trace = await _trace("abc")

    with pytest.raises(ExpressionError):
        await JsonValid(target_expr=source, parse=False).run(trace)


@pytest.mark.parametrize(
    "source", ["'a' * 1000", "[0] * 1000", "2 ** 64", "'%d' % 5", "'a' + 'b'"]
)
async def test_ordinary_arithmetic_still_works(source: str) -> None:
    trace = await _trace("abc")

    result = await JsonValid(target_expr=source, parse=False).run(trace)

    assert result.status == CheckStatus.PASS


async def test_deeply_nested_expression_is_rejected_cleanly() -> None:
    with pytest.raises(ValueError):
        JsonValid(target_expr="(" * 400 + "1" + ")" * 400)


async def test_expression_error_is_an_error_result_with_return_exception() -> None:
    scenario = (
        Scenario("expr_error")
        .interact("hi", "hi")
        .check(JsonValid(target_expr="trace.last.__class__"))
    )

    result = await scenario.run(return_exception=True)

    assert result.errored
    with pytest.raises(ExpressionError):
        await scenario.run()


class _CustomTrace(Trace, frozen=True):  # pyright: ignore[reportMissingTypeArgument]
    @property
    def tag(self) -> str:
        return '{"tagged": true}'

    @property
    def boom(self) -> str:
        raise RuntimeError("property failed")


async def test_custom_trace_property_is_readable() -> None:
    trace = await _CustomTrace.from_interactions(Interaction(inputs="q", outputs="a"))

    result = await JsonValid(target_expr="trace.tag").run(trace)

    assert result.status == CheckStatus.PASS


async def test_raising_property_is_an_expression_error() -> None:
    trace = await _CustomTrace.from_interactions(Interaction(inputs="q", outputs="a"))

    with pytest.raises(ExpressionError) as info:
        await JsonValid(target_expr="trace.boom").run(trace)

    assert isinstance(info.value.__cause__, RuntimeError)


async def test_plain_trace_rebuild_loses_subtype_property() -> None:
    custom = await _CustomTrace.from_interactions(Interaction(inputs="q", outputs="a"))
    plain = Trace(interactions=custom.interactions)

    result = await JsonValid(target_expr="trace.tag").run(plain)

    assert result.status == CheckStatus.ERROR
    assert result.details["value"] == repr(NoMatch(key="trace.tag"))
