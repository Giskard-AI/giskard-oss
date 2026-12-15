import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import pydantic

_warned: set[str] = set()
_silenced: ContextVar[bool] = ContextVar("_silenced", default=False)
# Frames inside pydantic (model_post_init runs there) or this package are not the
# caller to blame: point the warning at the first frame outside them.
_SKIP = (
    os.path.dirname(pydantic.__file__),
    os.path.dirname(os.path.dirname(__file__)),
)


@contextmanager
def silenced() -> Iterator[None]:
    """Library-internal builds: no warning, and the key stays free for user code."""
    token = _silenced.set(True)
    try:
        yield
    finally:
        _silenced.reset(token)


def warn_once(key: str, subject: str) -> None:
    """Emit one FutureWarning per ``key`` (DeprecationWarning is hidden by default)."""
    if _silenced.get() or key in _warned:
        return
    _warned.add(key)
    warnings.warn(
        f"{subject} is deprecated and will be removed in the next major release. "
        "Use the any-llm generator instead (`any_llm` generator kind, install with "
        "`pip install giskard-agents[any-llm]`). Until then the legacy path only "
        "receives critical and security fixes.",
        FutureWarning,
        skip_file_prefixes=_SKIP,
    )
