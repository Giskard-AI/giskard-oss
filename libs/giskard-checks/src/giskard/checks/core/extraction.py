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

from .interaction.trace import SELECT_CONTEXT, Trace


class _JSONPathStrMarker:
    """Marker placed in JSONPathStr metadata. Used by the enforcement test."""


_REQUIRED_JSONPATH_PREFIX = "trace."


@lru_cache(maxsize=1024)
def _parse(key: str) -> JSONPath:
    return parse(key)


def _validate_jsonpath_syntax(v: str) -> str:
    if not v.startswith(_REQUIRED_JSONPATH_PREFIX):
        raise ValueError(
            f"Invalid JSONPath expression {v!r}: path must start with 'trace.'"
        )
    try:
        _parse(v)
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
    expression: JSONPath = _parse(key)
    data = trace.model_dump(context=SELECT_CONTEXT)
    # `sessions` is a property, not a field: inject it, only when the path starts with
    # it, so descendant queries (`trace..x`) do not match every session twice.
    if key.startswith("trace.sessions"):
        data["sessions"] = {
            n: v.model_dump(context=SELECT_CONTEXT) for n, v in trace.sessions.items()
        }
    matches: list[DatumInContext] = expression.find({"trace": data})

    if len(matches) > 1 or _is_list_expression(expression):
        return [m.value for m in matches]

    return matches[0].value if matches else NoMatch(key=key)


def provided_or_resolve[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    trace: TraceType,
    key: str | MISSING = MISSING,  # pyright: ignore[reportInvalidTypeForm]
    value: Any = MISSING,
) -> Any:
    if key is MISSING or value is not MISSING:
        return value

    return resolve(trace, key)
