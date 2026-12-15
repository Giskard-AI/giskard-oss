"""PROTOTYPE (throwaway): eager plain-data view of a Trace for jsonpath-ng.

Question: can ~25 lines replace the 250-line lazy ``_View`` classes?
Walk models once into plain dict/list/tuple (fields + public properties),
let jsonpath-ng see only builtins, no unwrap step.
"""

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

_PROPS = (property, __import__("functools").cached_property)


@lru_cache(maxsize=256)
def _names(cls: type[BaseModel]) -> tuple[str, ...]:
    names = [*cls.model_fields, *cls.model_computed_fields]
    for k in cls.__mro__:
        if k not in BaseModel.__mro__:
            names += [n for n, a in vars(k).items() if isinstance(a, _PROPS)]
    return tuple(n for n in dict.fromkeys(names) if not n.startswith("_"))


def to_plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        out: dict[str, Any] = {}
        for n in _names(type(value)):
            try:
                out[n] = to_plain(getattr(value, n))
            except Exception:  # noqa: BLE001 - raising property is skipped
                continue
        out.update(
            {
                k: to_plain(v)
                for k, v in (value.model_extra or {}).items()
                if not k.startswith("_")
            }
        )
        return out
    if isinstance(value, Mapping):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return (
            type(value)(to_plain(v) for v in value)
            if not hasattr(value, "_fields")
            else type(value)(*(to_plain(v) for v in value))
        )
    return value
