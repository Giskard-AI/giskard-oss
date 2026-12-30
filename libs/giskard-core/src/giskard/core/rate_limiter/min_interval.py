"""Basic rate limiter implementation with RPM and concurrency limits."""

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Self, override
from weakref import WeakValueDictionary

from pydantic import Field, PrivateAttr

from .base import BaseRateLimiter


class _MinIntervalRateLimiterState:
    """Internal state for MinIntervalRateLimiter: semaphore and next allowed request time."""

    semaphore: asyncio.Semaphore | None
    next_request_time: float

    def __init__(self, max_concurrent: int | None):
        self.semaphore = (
            asyncio.Semaphore(max_concurrent) if max_concurrent is not None else None
        )
        self.next_request_time = time.monotonic()

    async def wait_for_slot(self, interval: float) -> None:
        """Wait for a start slot and advance the shared schedule.

        Parameters
        ----------
        interval : float
            Time in seconds between scheduled starts.
        """
        key = (self, asyncio.get_running_loop())
        lock = _admission_locks.get(key)
        ready = time.monotonic()
        if lock is None:
            if ready >= self.next_request_time:
                self.next_request_time = ready + interval
                return
            lock = _admission_locks[key] = asyncio.Lock()

        async with lock:
            slot = max(ready, self.next_request_time)
            while (now := time.monotonic()) < slot:
                await asyncio.sleep(slot - now)

            # Keep the cadence through ordinary jitter. If the following
            # slot is already due, restart instead of admitting a burst.
            if now >= slot + interval:
                slot = now
            self.next_request_time = slot + interval


# Contended locks bind to an event loop. Share a lock only while callers are
# waiting for admission on the same loop and limiter state.
_admission_locks: WeakValueDictionary[
    tuple[_MinIntervalRateLimiterState, asyncio.AbstractEventLoop], asyncio.Lock
] = WeakValueDictionary()


@BaseRateLimiter.register("min_interval_rate_limiter")
class MinIntervalRateLimiter(BaseRateLimiter):
    """Rate limiter with minimum interval between requests and optional max concurrency.

    Enforces a minimum time between the start of consecutive requests (e.g. RPM limit)
    and optionally limits how many requests can run concurrently.
    """

    min_interval: float = Field(..., ge=0)
    max_concurrent: int | None = Field(default=None, ge=1)

    _state: _MinIntervalRateLimiterState = PrivateAttr()

    @asynccontextmanager
    async def throttle(self) -> AsyncGenerator[float]:
        """Wait until the next request can start.

        Yields
        ------
        float
            Seconds spent waiting for capacity and the minimum interval.
        """
        start_time = time.monotonic()
        state = self._state
        semaphore = state.semaphore
        if semaphore is not None:
            await semaphore.acquire()
        try:
            if self.min_interval > 0:
                await state.wait_for_slot(self.min_interval)
            yield time.monotonic() - start_time
        finally:
            if semaphore is not None:
                semaphore.release()

    @override
    def initialize_state(self, existing: Self | None = None) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Initialize state, sharing from an existing instance or creating fresh."""
        if existing is None:
            self._state = _MinIntervalRateLimiterState(self.max_concurrent)
        else:
            self._state = existing._state

    @classmethod
    def from_rpm(
        cls, rpm: int, max_concurrent: int | None = None, id: str | None = None
    ) -> "MinIntervalRateLimiter":
        """Create a rate limiter from requests-per-minute (RPM).

        Parameters
        ----------
        rpm : int
            Maximum requests per minute. Must be greater than 0.
        max_concurrent : int or None, optional
            Maximum concurrent requests allowed, or None for no limit.
        id : str or None, optional
            Unique identifier. Auto-generated if not provided.

        Returns
        -------
        MinIntervalRateLimiter
            Configured for the given RPM and concurrency.

        Raises
        ------
        ValueError
            If rpm is less than or equal to 0.
        """
        if rpm <= 0:
            raise ValueError("RPM must be greater than 0")

        return cls(
            min_interval=60.0 / rpm,
            max_concurrent=max_concurrent,
            id=id or str(uuid.uuid4()),
        )
