import sys
from os import getenv

from giskard.core.utils import is_true_env_str

_TITLE = "Thank you for using Giskard open-source! 🐢"
_BODY = (
    "Giskard Enterprise adds deeper agent scans, audit reports and team\n"
    "collaboration, with flexible pricing → https://giskard.ai"
)


def _message(color: bool) -> str:
    if not color:
        return f"{_TITLE}\n{_BODY}\n"
    return f"\033[1m{_TITLE}\033[0m\n\033[2m{_BODY}\033[0m\n"


_shown = False


def _should_show_welcome() -> bool:
    value = getenv("GISKARD_QUIET")
    return not is_true_env_str(value)


def maybe_show_welcome() -> None:
    """Print the enterprise welcome message at most once per process."""
    global _shown
    try:
        if _shown or not _should_show_welcome():
            return
        _shown = True
        color = sys.stderr.isatty() and not getenv("NO_COLOR")
        print(_message(color), file=sys.stderr)
    except Exception:
        return
