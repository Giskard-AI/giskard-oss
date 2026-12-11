from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Annotated, Any, override

from jinja2 import Undefined
from jsonpath_ng import (
    Child,
    DatumInContext,
    Descendants,
    Fields,
    Intersect,
    JSONPath,
    Slice,
    Union,
    Where,
    WhereNot,
    parse,
)
from jsonpath_ng.exceptions import JsonPathLexerError, JsonPathParserError
from pydantic import AfterValidator, BaseModel, Field
from pydantic.experimental.missing_sentinel import MISSING

from .expressions import TraceExprStr, evaluate
from .interaction import Trace


class _JSONPathStrMarker:
    """Marker placed in JSONPathStr metadata. Used by the enforcement test."""


_REQUIRED_JSONPATH_PREFIX = "trace."


def _validate_jsonpath_syntax(v: str) -> str:
    if not v.startswith(_REQUIRED_JSONPATH_PREFIX):
        raise ValueError(
            f"Invalid JSONPath expression {v!r}: path must start with 'trace.'"
        )
    try:
        parse(v)
        return v
    except (JsonPathLexerError, JsonPathParserError) as e:
        raise ValueError(f"Invalid JSONPath expression {v!r}: {e}") from e


JSONPathStr = Annotated[
    str, AfterValidator(_validate_jsonpath_syntax), _JSONPathStrMarker()
]


class NoMatch(BaseModel):
    """Indicates that a key was provided but no match was found during extraction.

    This class is returned by the `provided` function when a JSONPath expression
    doesn't match any value in the data structure.
    """

    key: str = Field(
        ..., description="The key that was provided but no match was found"
    )

    @override
    def __str__(self) -> str:
        return f"No match for key: {self.key}"

    @override
    def __repr__(self) -> str:
        return f"NoMatch(key={self.key})"


def _is_list_expression(expression: JSONPath) -> bool:
    if isinstance(expression, Descendants):
        return True

    if isinstance(expression, Child):
        return _is_list_expression(expression.right) or _is_list_expression(
            expression.left
        )

    if isinstance(expression, Where | WhereNot):
        return _is_list_expression(expression.left)

    if isinstance(expression, Slice | Union | Intersect):
        return True

    if isinstance(expression, Fields):
        return len(expression.fields) > 1 or "*" in expression.fields

    return False


def resolve[TraceType: Trace](trace: TraceType, key: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    expression: JSONPath = parse(key)
    data = trace.model_dump()
    # `sessions` is a property, not a field: inject it, only when the path names
    # it, so descendant queries (`trace..x`) do not match every session twice.
    if "sessions" in key:
        data["sessions"] = {n: v.model_dump() for n, v in trace.sessions.items()}
    matches: list[DatumInContext] = expression.find({"trace": data})

    if len(matches) > 1 or _is_list_expression(expression):
        return [m.value for m in matches]

    return matches[0].value if matches else NoMatch(key=key)


def resolve_expr[TraceType: Trace](trace: TraceType, expr: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    value = evaluate(trace, expr)
    if isinstance(value, Undefined):
        return NoMatch(key=expr)
    # List-ness is decided by the value's type. Lists/tuples/sets are kept; other
    # iterables (generators from `map`/`select`) are materialized. Pydantic models
    # are iterable but are live objects, not lists.
    if isinstance(value, Iterable) and not isinstance(
        value,
        str | bytes | bytearray | Mapping | BaseModel | list | tuple | AbstractSet,
    ):
        return list(value)
    return value


def to_json_like(value: Any) -> Any:
    """Plain-data view of a live value: models are dumped, containers recursed.

    Use it wherever a resolved value must become JSON-like data (Rego input,
    anything that serializes). Other values pass through unchanged.
    """
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Mapping):
        return {k: to_json_like(v) for k, v in value.items()}
    if isinstance(value, list | tuple | AbstractSet):
        return [to_json_like(v) for v in value]
    return value


_SCALARS = frozenset({str, int, float, bool, bytes, type(None)})


def dump_models(value: Any) -> Any:
    """Dump pydantic models to plain data, keeping container types (set, tuple...).

    Unlike :func:`to_json_like` this does not turn sets into lists, so equality
    on unordered values is preserved. A container holding no model is returned
    as is (no copy); views such as ``dict_keys`` are left alone.
    """
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, Mapping):
        dumped = {
            k: v if type(v) in _SCALARS else dump_models(v) for k, v in value.items()
        }
        unchanged = all(dumped[k] is v for k, v in value.items())
        return value if unchanged else dumped
    if isinstance(value, list | tuple | set | frozenset):
        items = [v if type(v) in _SCALARS else dump_models(v) for v in value]
        named = hasattr(value, "_fields")
        plain = type(value) in (list, tuple, set, frozenset)
        if (plain or named) and all(a is b for a, b in zip(items, value, strict=True)):
            return value
        if named:
            cls: Any = type(value)
            return cls(*items)
        # Rebuild as the plain base type: a subclass may have a custom __init__.
        base = next(t for t in (list, tuple, set, frozenset) if isinstance(value, t))
        return base(items)
    return value


def key_or_expr(
    key: str | MISSING, expr: str | MISSING, default: str | MISSING = MISSING
) -> str:
    """The selector actually used to resolve a value (expr > key > default), for messages.

    Same order as :func:`provided_or_resolve`. Returns ``""`` when none is set,
    i.e. the value was supplied directly: callers building messages for a
    resolved (``NoMatch``) value always have a selector.
    """
    for selector in (expr, key, default):
        if selector is not MISSING:
            return selector
    return ""


def provided_or_resolve[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    trace: TraceType,
    key: str | MISSING = MISSING,
    value: Any = MISSING,
    expr: TraceExprStr | MISSING = MISSING,
    default: TraceExprStr | MISSING = MISSING,
) -> Any:
    """Direct value > ``expr`` > ``key`` > ``default`` expression (the check's ClassVar)."""
    if value is not MISSING:
        return value
    if expr is not MISSING:
        return resolve_expr(trace, expr)
    if key is not MISSING:
        return resolve(trace, key)
    if default is not MISSING:
        return resolve_expr(trace, default)
    return value
