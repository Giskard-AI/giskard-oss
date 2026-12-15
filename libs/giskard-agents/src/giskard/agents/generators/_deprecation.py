import warnings

_warned: set[str] = set()


def warn_once(key: str, subject: str, stacklevel: int = 3) -> None:
    """Emit one FutureWarning per ``key`` (DeprecationWarning is hidden by default)."""
    if key in _warned:
        return
    _warned.add(key)
    warnings.warn(
        f"{subject} is deprecated and will be removed in the next major release. "
        "Use the any-llm generator instead (`any_llm` generator kind, install with "
        "`pip install giskard-agents[any-llm]`). Until then the legacy path only "
        "receives critical and security fixes.",
        FutureWarning,
        stacklevel=stacklevel,
    )
