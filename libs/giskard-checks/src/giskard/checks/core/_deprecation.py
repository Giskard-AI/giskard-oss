import threading
import warnings
from pathlib import Path

import giskard.core
import pydantic

_SUPPORT_POLICY = (
    "https://github.com/Giskard-AI/giskard-oss/blob/main/docs/support-policy.md"
)
_warned: set[str] = set()
_lock = threading.Lock()

# Attribute the warning to the user's call site: it fires inside a pydantic
# validator, and Python's default filter hides DeprecationWarnings raised
# outside ``__main__``.
_SKIP_PREFIXES = (
    str(Path(pydantic.__file__).parent),
    str(Path(giskard.core.__file__).parent),
    str(Path(__file__).parent.parent),
)


def warn_once(key: str, subject: str, replacement: str) -> None:
    """Emit one DeprecationWarning per process for ``key``, naming the replacement."""
    # Under the lock so threads warn once; the key is recorded only after
    # ``warn`` returns, so ``-W error`` (which raises) keeps raising.
    with _lock:
        if key in _warned:
            return
        warnings.warn(
            f"{subject} is deprecated and will be removed in the next major release. "
            f"Use `{replacement}` instead (trace expression). Until then the JSONPath "
            f"path only receives critical and security fixes; see {_SUPPORT_POLICY}",
            DeprecationWarning,
            skip_file_prefixes=_SKIP_PREFIXES,
        )
        _warned.add(key)
