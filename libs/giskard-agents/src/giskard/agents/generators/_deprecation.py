import warnings

_SUPPORT_POLICY = (
    "https://github.com/Giskard-AI/giskard-oss/blob/main/docs/support-policy.md"
)
_warned: set[str] = set()


def warn_once(key: str, subject: str, stacklevel: int = 3) -> None:
    """Emit one DeprecationWarning per process for ``key``, naming the replacement."""
    if key in _warned:
        return
    _warned.add(key)
    warnings.warn(
        f"{subject} is deprecated and will be removed in the next major release. "
        "Use the any-llm generator instead (`any_llm` generator kind, install with "
        "`pip install giskard-agents[any-llm]`). Until then the legacy path only "
        f"receives critical and security fixes; see {_SUPPORT_POLICY}",
        DeprecationWarning,
        stacklevel=stacklevel,
    )
