"""List-ness of an expression result is decided by the returned value's type."""

import pytest
from giskard.checks import CheckStatus, Equals, Interaction, Trace


async def _trace(*outputs: object) -> Trace:  # pyright: ignore[reportMissingTypeArgument]
    return await Trace.from_interactions(
        *(Interaction(inputs="q", outputs=o) for o in outputs)
    )


@pytest.mark.parametrize(
    "outputs",
    [["a", "b"], ("a", "b"), {"a", "b"}, frozenset({"a", "b"})],
    ids=["list", "tuple", "set", "frozenset"],
)
async def test_list_like_results_are_lists_for_match_any(outputs: object) -> None:
    trace = await _trace(outputs)

    result = await Equals(
        target_expr="trace.last.outputs", expected_value="a", match="any"
    ).run(trace)

    assert result.status == CheckStatus.PASS


async def test_generator_results_are_materialized_for_match_all() -> None:
    trace = await _trace("a", "a", "b")

    all_a = await Equals(
        target_expr="trace.interactions | map(attribute='outputs')",
        expected_value="a",
        match="all",
    ).run(trace)
    any_b = await Equals(
        target_expr="trace.interactions | select('defined') | map(attribute='outputs')",
        expected_value="b",
        match="any",
    ).run(trace)

    assert all_a.status == CheckStatus.FAIL
    assert any_b.status == CheckStatus.PASS


@pytest.mark.parametrize("match", ["any", "all", "none"])
async def test_one_element_list_stays_a_list(match: str) -> None:
    trace = await _trace(["a"])

    result = await Equals(
        target_expr="trace.last.outputs",
        expected_value="a",
        match=match,  # pyright: ignore[reportArgumentType]
    ).run(trace)

    assert result.status == (CheckStatus.FAIL if match == "none" else CheckStatus.PASS)


@pytest.mark.parametrize(
    "outputs", ["abc", b"abc", {"a": 1}], ids=["str", "bytes", "dict"]
)
async def test_str_bytes_and_dict_are_never_lists(outputs: object) -> None:
    trace = await _trace(outputs)

    result = await Equals(
        target_expr="trace.last.outputs", expected_value="a", match="any"
    ).run(trace)

    assert result.status == CheckStatus.ERROR
    assert "Expected a list" in (result.message or "")


async def test_pydantic_models_are_live_objects_not_lists() -> None:
    from pydantic import BaseModel

    class Doc(BaseModel):
        title: str

    trace = await _trace(Doc(title="a"))

    result = await Equals(
        target_expr="trace.last.outputs", expected_value="a", match="any"
    ).run(trace)

    assert result.status == CheckStatus.ERROR
    assert "Expected a list" in (result.message or "")
