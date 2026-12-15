import re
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
from pydantic import AfterValidator, BaseModel, Field, TypeAdapter
from pydantic.experimental.missing_sentinel import MISSING

from .interaction import Trace, selectable


class _JSONPathStrMarker:
    """Marker placed in JSONPathStr metadata. Used by the enforcement test."""


_REQUIRED_JSONPATH_PREFIX = "trace."
_ROOT_NAME = re.compile(r"trace\.([A-Za-z]\w*)")
_ANY = TypeAdapter(Any)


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


def _selector_data(trace: Trace) -> dict[str, Any]:  # pyright: ignore[reportMissingTypeArgument]
    # Every trace (nested ones too) keeps `last`, as when it was a computed field.
    data = trace.model_dump()
    data["last"] = data["interactions"][-1] if data["interactions"] else None
    return data


def _plain(value: Any) -> Any:
    if isinstance(value, Trace):
        return _selector_data(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    return _ANY.dump_python(value)


def resolve[TraceType: Trace](trace: TraceType, key: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    expression: JSONPath = _parse(key)
    data = _selector_data(trace)
    # A selectable is not in dumps. Add it only when the path starts with its
    # name: only that one runs, and `trace..x` does not search inside it.
    name = top[1] if (top := _ROOT_NAME.match(key)) else None
    if (
        name
        and name not in data
        and isinstance(getattr(type(trace), name, None), selectable)
    ):
        data[name] = _plain(getattr(trace, name))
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
