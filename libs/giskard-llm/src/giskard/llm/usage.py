"""Context-scoped collection of LLM token usage.

A producer that needs a token total for a unit of work (for example a suite
run) opens :func:`collect_usage` and reads :meth:`UsageCollector.snapshot` when
it is done. Instrumentation points report every completion they make through
:func:`record_usage`, which is a no-op when no collector is active, so the
collection costs nothing outside a scope.

The collector is held in a :class:`~contextvars.ContextVar`, so it follows
``await`` and tasks created inside the scope (``asyncio.TaskGroup``,
``asyncio.gather``) but not a plain :class:`threading.Thread`, which starts
with an empty context.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .types import Usage


class UsageCollector:
    """Mutable accumulator for the token usage reported inside one scope."""

    def __init__(self) -> None:
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0

    def add(self, usage: Usage | None) -> None:
        """Add one completion's usage.

        Parameters
        ----------
        usage : Usage or None
            Usage reported by a completion. ``None`` means the provider
            reported no counts, which adds nothing.
        """
        if usage is None:
            return
        self._input_tokens += usage.input_tokens
        self._output_tokens += usage.output_tokens
        self._total_tokens += usage.total_tokens

    def snapshot(self) -> Usage:
        """Return the totals accumulated so far as an immutable ``Usage``."""
        return Usage(
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._total_tokens,
        )


_active_collector: ContextVar[UsageCollector | None] = ContextVar(
    "giskard_usage_collector", default=None
)


def record_usage(usage: Usage | None) -> None:
    """Report ``usage`` to the collector active in the current context.

    Outside a :func:`collect_usage` scope this does nothing.
    """
    collector = _active_collector.get()
    if collector is not None:
        collector.add(usage)


@contextmanager
def collect_usage() -> Iterator[UsageCollector]:
    """Collect the token usage reported inside this scope into a fresh collector.

    Yields
    ------
    UsageCollector
        The collector that receives usage reported while the scope is open.
    """
    collector = UsageCollector()
    token = _active_collector.set(collector)
    try:
        yield collector
    finally:
        _active_collector.reset(token)
