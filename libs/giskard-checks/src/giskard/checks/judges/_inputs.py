"""Shared input resolution helpers for LLM judges."""

from collections.abc import Sequence
from typing import Any, NamedTuple

from pydantic.experimental.missing_sentinel import MISSING

from ..core.extraction import NoMatch, key_or_expr, provided_or_resolve
from ..core.interaction import Trace
from ..core.result import CheckResult


class ResolvableInput(NamedTuple):
    """A judge input that may be supplied directly or extracted from the trace.

    Attributes
    ----------
    name : str
        Human-readable label used to build the error message (e.g. ``"answer"``,
        reported as ``"No value found for answer selector '...'."``) and to name the
        resolved value in ``details``.
    key : str | MISSING
        JSONPath expression used when ``value`` and ``expr`` are ``MISSING``.
    value : Any
        Directly-provided value, which takes priority over ``key``.
    expr : str | MISSING
        Trace expression used when ``value`` is ``MISSING``; takes priority
        over ``key``.
    default : str | MISSING
        The check's default trace expression, used last when nothing else is set.
    key_field : str | None
        Name of the model field holding ``key``, used as the ``details`` entry
        so users can act on the reported key. Defaults to ``f"{name}_key"``,
        which is correct for every input whose field follows that convention;
        the subject input passes ``"target_key"`` explicitly, since its domain
        label ("answer", "output") is only a read alias there.
    """

    name: str
    key: str | MISSING
    value: Any
    key_field: str | None = None
    expr: str | MISSING = MISSING
    default: str | MISSING = MISSING


def resolve_inputs[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    trace: TraceType,
    *inputs: ResolvableInput,
) -> list[Any]:
    """Resolve each input once, in order (direct value > expr > key > default)."""
    return [
        provided_or_resolve(
            trace, key=i.key, value=i.value, expr=i.expr, default=i.default
        )
        for i in inputs
    ]


def error_if_unresolved(
    inputs: Sequence[ResolvableInput], resolved: Sequence[Any]
) -> CheckResult | None:
    """Return ERROR for the first input whose resolved value is ``NoMatch``.

    ``resolved`` is the output of :func:`resolve_inputs` for the same
    ``inputs``, so each value is extracted once and then reused to build the
    prompt. Inputs are checked in the order given, so callers should list the
    most fundamental one first: on a fully missing trace every key misses, and
    the first reported is the one most likely to explain the misconfiguration.

    Returning ERROR (rather than FAIL) keeps an unresolvable key distinct from
    a genuine judge verdict: ``Not(...)`` inverts PASS/FAIL but leaves ERROR
    untouched, so a broken key cannot be laundered into a green result.

    Returns ``None`` when every input resolves (including to empty strings).
    """
    for (name, key, _, key_field, expr, default), value in zip(
        inputs, resolved, strict=True
    ):
        if isinstance(value, NoMatch):
            source = key_or_expr(key, expr, default)
            return CheckResult.error(
                message=f"No value found for {name} selector '{source}'.",
                details={key_field or f"{name}_key": source, name: repr(value)},
            )

    return None
