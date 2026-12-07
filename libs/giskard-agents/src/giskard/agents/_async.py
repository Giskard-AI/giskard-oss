import asyncio
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar

_T = TypeVar("_T")


async def gather_cancel_on_error(
    coros: Iterable[Coroutine[Any, Any, _T]],
) -> list[_T]:
    """Run coroutines concurrently, cancelling sibling tasks on the first failure.

    Uses ``asyncio.TaskGroup`` so remaining tasks are cancelled immediately if any
    task raises, then unwraps the resulting ``ExceptionGroup`` to re-raise the
    first exception directly so callers see the same exception types as
    ``asyncio.gather``.
    """
    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(coro) for coro in coros]
        return [task.result() for task in tasks]
    except ExceptionGroup as eg:
        raise eg.exceptions[0]
