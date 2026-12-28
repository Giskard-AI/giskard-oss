"""Utility constants and helpers for the Giskard library ecosystem."""

import warnings
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

GISKARD_LIBS = frozenset(
    [
        "giskard-core",
        "giskard-checks",
        "giskard-scan",
        "giskard-agents",
        "giskard-llm",
    ]
)

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on", "t", "y"})


def is_true_env_str(value: str | None) -> bool:
    """Return whether an environment-variable value represents true.

    Parameters
    ----------
    value : str or None
        Environment-variable value to parse.
    """
    return value is not None and value.strip().lower() in _TRUTHY_ENV_VALUES


def get_lib_version(lib: str, default: str = "unknown") -> str:
    try:
        return version(lib)
    except PackageNotFoundError:
        return default


def _get_libs_version(
    libs: Iterable[str], /, default: str = "unknown"
) -> dict[str, str]:
    return {lib: get_lib_version(lib, default) for lib in libs}


GISKARD_LIBS_VERSIONS = _get_libs_version(GISKARD_LIBS, "not_installed")


_warned: set[str] = set()


def warn_once(
    key: str,
    message: str,
    category: type[Warning] = FutureWarning,
    stacklevel: int = 2,
    **kwargs: Any,
) -> None:
    """Emit ``message`` the first time ``key`` is seen in this process.

    ``stacklevel`` and extra ``kwargs`` (e.g. ``skip_file_prefixes``) are
    forwarded to :func:`warnings.warn`; ``stacklevel`` is relative to the
    caller of this function.
    """
    if key in _warned:
        return
    _warned.add(key)
    warnings.warn(message, category, stacklevel=stacklevel + 1, **kwargs)
