"""Sandboxed Jinja expressions evaluated on a live ``Trace``."""

from functools import cached_property, lru_cache
from types import ModuleType
from typing import Annotated, Any

from jinja2 import ChainableUndefined, TemplateSyntaxError, Undefined
from jinja2.exceptions import SecurityError
from jinja2.sandbox import SandboxedEnvironment
from pydantic import AfterValidator, BaseModel

from .interaction import Trace


class ExpressionError(ValueError):
    """Raised when a trace expression fails to evaluate.

    The original exception is chained as ``__cause__``.
    """


class _TraceExprStrMarker:
    """Marker placed in TraceExprStr metadata. Used by the enforcement test."""


def _is_model_data(obj: BaseModel, name: str) -> bool:
    """Whether ``name`` is a field, extra or own property (not the pydantic API)."""
    cls = type(obj)
    return (
        name in cls.model_fields
        or name in cls.model_computed_fields
        or name in (obj.model_extra or {})
        or any(
            isinstance(vars(k).get(name), property | cached_property)
            for k in cls.__mro__
            if k not in BaseModel.__mro__
        )
    )


class _StrictEnvironment(SandboxedEnvironment):
    """Sandbox that only lets expressions read plain data.

    It never consults the global template policy, so ``set_template_policy()``
    cannot loosen what an expression may reach. Nothing is callable: methods,
    classes and modules are unreachable, and a blocked read raises instead of
    degrading to a missing value.
    """

    def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
        if not super().is_safe_attribute(obj, attr, value):
            return False
        if isinstance(value, Undefined):
            return True  # chaining off a missing value, which is itself callable
        if isinstance(value, type | ModuleType) or callable(value):
            return False
        return not isinstance(obj, BaseModel) or _is_model_data(obj, attr)

    def is_safe_callable(self, obj: Any) -> bool:
        return False

    def unsafe_undefined(self, obj: Any, attribute: str) -> Any:
        raise SecurityError(
            f"access to attribute {attribute!r} of {type(obj).__name__!r} object is unsafe"
        )


# ChainableUndefined so a missing step mid-path (``trace.last.nope.x``) is a
# missing value rather than an error.
_ENV = _StrictEnvironment(undefined=ChainableUndefined)


@lru_cache(maxsize=256)
def _compile(source: str):
    return _ENV.compile_expression(source, undefined_to_none=False)


_MAX_SOURCE_LENGTH = 1000


def _validate_source(source: str) -> str:
    if len(source) > _MAX_SOURCE_LENGTH:
        raise ValueError(
            f"Expression is too long ({len(source)} > {_MAX_SOURCE_LENGTH} characters)"
        )
    try:
        _compile(source)
    except TemplateSyntaxError as e:
        raise ValueError(f"Invalid trace expression {source!r}: {e}") from e
    return source


TraceExprStr = Annotated[str, AfterValidator(_validate_source), _TraceExprStrMarker()]


def evaluate(trace: Trace, source: str) -> Any:  # pyright: ignore[reportMissingTypeArgument]
    """Evaluate ``source`` on ``trace``; a missing value comes back as ``Undefined``."""
    try:
        return _compile(source)(trace=trace)
    except Exception as e:  # noqa: BLE001 - every evaluation failure gets the same wrapper
        raise ExpressionError(f"Failed to evaluate expression {source!r}: {e}") from e
