"""``expected_value`` / ``keyword`` / ``pattern`` take exactly one of direct, ``*_expr``, ``*_key``."""

from typing import Any

import pytest
from giskard.checks import (
    CheckStatus,
    Equals,
    Interaction,
    RegexMatching,
    StringMatching,
    Trace,
)
from pydantic import ValidationError

TRACE = Trace(
    interactions=[
        Interaction(
            inputs="in",
            outputs="Hello World",
            metadata={"expected": "Hello World", "kw": "world", "pat": r"W\w+"},
        )
    ]
)

# (class, other required kwargs, direct field name, direct value, expr, key)
FAMILIES: list[tuple[Any, dict[str, Any], str, Any, str, str]] = [
    (
        Equals,
        {},
        "expected_value",
        "Hello World",
        "trace.last.metadata.expected",
        "trace.last.metadata.expected",
    ),
    (
        StringMatching,
        {"case_sensitive": False},
        "keyword",
        "world",
        "trace.last.metadata.kw",
        "trace.last.metadata.kw",
    ),
    (
        RegexMatching,
        {},
        "pattern",
        r"W\w+",
        "trace.last.metadata.pat",
        "trace.last.metadata.pat",
    ),
]
IDS = [f[0].__name__ for f in FAMILIES]


@pytest.mark.parametrize(
    ("cls", "extra", "field", "value", "expr", "key"), FAMILIES, ids=IDS
)
async def test_expr_alone_is_accepted_and_resolved(
    cls: Any, extra: dict[str, Any], field: str, value: Any, expr: str, key: str
) -> None:
    check = cls(**extra, **{f"{field}_expr": expr})
    result = await check.run(TRACE)
    assert result.status == CheckStatus.PASS


@pytest.mark.parametrize(
    ("cls", "extra", "field", "value", "expr", "key"), FAMILIES, ids=IDS
)
async def test_expr_round_trips(
    cls: Any, extra: dict[str, Any], field: str, value: Any, expr: str, key: str
) -> None:
    check = cls(**extra, **{f"{field}_expr": expr})
    dumped = check.model_dump(mode="json")
    assert dumped[f"{field}_expr"] == expr
    assert cls.model_validate(dumped).model_dump(mode="json") == dumped


@pytest.mark.parametrize(
    ("cls", "extra", "field", "value", "expr", "key"), FAMILIES, ids=IDS
)
def test_zero_sources_is_rejected_and_names_expr_first(
    cls: Any, extra: dict[str, Any], field: str, value: Any, expr: str, key: str
) -> None:
    with pytest.raises(ValidationError, match=f"Exactly one of '{field}_expr'"):
        cls(**extra)


@pytest.mark.parametrize(
    ("cls", "extra", "field", "value", "expr", "key"), FAMILIES, ids=IDS
)
@pytest.mark.parametrize(
    "pair", [("direct", "expr"), ("direct", "key"), ("expr", "key")]
)
def test_two_sources_is_rejected(
    cls: Any,
    extra: dict[str, Any],
    field: str,
    value: Any,
    expr: str,
    key: str,
    pair: tuple[str, str],
) -> None:
    sources = {
        "direct": {field: value},
        "expr": {f"{field}_expr": expr},
        "key": {f"{field}_key": key},
    }
    kwargs = {**extra, **sources[pair[0]], **sources[pair[1]]}
    with pytest.raises(ValidationError, match=field):
        cls(**kwargs)


@pytest.mark.parametrize(
    ("cls", "extra", "field", "value", "expr", "key"), FAMILIES, ids=IDS
)
async def test_no_match_message_names_the_expr(
    cls: Any, extra: dict[str, Any], field: str, value: Any, expr: str, key: str
) -> None:
    check = cls(**extra, **{f"{field}_expr": "trace.last.metadata.nope"})
    result = await check.run(TRACE)
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert "trace.last.metadata.nope" in result.message
