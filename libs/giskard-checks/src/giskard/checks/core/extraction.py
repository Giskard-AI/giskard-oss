from functools import lru_cache
from typing import Annotated, Any, override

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

from ._live_view import unwrap, wrap
from .interaction import Trace


class _JSONPathStrMarker:
    """Marker placed in JSONPathStr metadata. Used by the enforcement test."""


_REQUIRED_JSONPATH_PREFIX = "trace."


@lru_cache(maxsize=1024)
def _parse_cached(key: str) -> JSONPath:
    """Parse a JSONPath once per distinct key (parsing costs ~4 ms).

    Parse errors are raised, not cached.
    """
    return parse(key)


def _validate_jsonpath_syntax(v: str) -> str:
    if not v.startswith(_REQUIRED_JSONPATH_PREFIX):
        raise ValueError(
            f"Invalid JSONPath expression {v!r}: path must start with 'trace.'"
        )
    try:
        _parse_cached(v)
        return v
    except (JsonPathLexerError, JsonPathParserError) as e:
        raise ValueError(f"Invalid JSONPath expression {v!r}: {e}") from e


# Selector guarantee: a selector runs no code beyond reading public ``Trace`` data
# (fields, computed fields, public properties, non-underscore mapping keys) and
# cannot reach anything outside it. Denial of service is not guaranteed: path
# depth and result size scale with the trace.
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
    expression: JSONPath = _parse_cached(key)
    matches: list[DatumInContext] = expression.find({"trace": wrap(trace)})

    if len(matches) > 1 or _is_list_expression(expression):
        return [unwrap(m.value) for m in matches]

    return unwrap(matches[0].value) if matches else NoMatch(key=key)


def provided_or_resolve[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    trace: TraceType,
    key: str | MISSING = MISSING,
    value: Any = MISSING,
) -> Any:
    if key is MISSING or value is not MISSING:
        return value

    return resolve(trace, key)
