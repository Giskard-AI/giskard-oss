"""Lazy read-only view of a ``Trace`` that ``jsonpath-ng`` can walk.

See ``docs/adr/0001-live-view-for-trace-selectors.md``. The view implements only
what ``jsonpath-ng`` calls on a dict (``.get``, ``[]``, ``.keys()``, ``len``) and
wraps children on access, so no whole-trace ``model_dump()`` is needed.

Visible: public fields, computed fields and public properties of pydantic models,
and non-underscore keys of mappings. Hidden: underscore names, pydantic API names
(``model_dump``, ``model_config``...) and arbitrary non-pydantic objects.
"""

from collections.abc import Iterator, Mapping
from functools import cached_property
from typing import Any

from pydantic import BaseModel

__all__ = ["unwrap", "wrap"]

_PROPERTY_TYPES = (property, cached_property)


def _model_names(cls: type[BaseModel]) -> list[str]:
    names = [*cls.model_fields, *cls.model_computed_fields]
    for klass in cls.__mro__:
        if klass in BaseModel.__mro__:
            continue
        names += [
            name
            for name, attr in vars(klass).items()
            if isinstance(attr, _PROPERTY_TYPES)
        ]
    return [n for n in dict.fromkeys(names) if not n.startswith("_")]


def _is_hidden_key(key: Any) -> bool:
    return isinstance(key, str) and key.startswith("_")


# The views subclass ``dict`` (with no storage) because jsonpath-ng's ``..``
# operator recurses only into ``dict`` and ``list`` instances.
class _ModelView(dict[str, Any]):
    def __init__(self, model: BaseModel) -> None:
        super().__init__()
        self._model = model
        self._names = _model_names(type(model))
        extra = model.model_extra or {}
        self._names += [n for n in extra if not _is_hidden_key(n)]

    def __getitem__(self, key: str) -> Any:
        if key not in self._names:
            raise KeyError(key)
        return wrap(getattr(self._model, key))

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self._names else default

    def __contains__(self, key: object) -> bool:
        return key in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def keys(self) -> Any:
        return tuple(self._names)

    def values(self) -> Any:
        return [self[n] for n in self._names]

    def items(self) -> Any:
        return [(n, self[n]) for n in self._names]


class _MapView(dict[Any, Any]):
    def __init__(self, mapping: Mapping[Any, Any]) -> None:
        super().__init__()
        self._mapping = mapping

    def _visible(self) -> list[Any]:
        return [k for k in self._mapping if not _is_hidden_key(k)]

    def __getitem__(self, key: Any) -> Any:
        if _is_hidden_key(key):
            raise KeyError(key)
        return wrap(self._mapping[key])

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        return not _is_hidden_key(key) and key in self._mapping

    def __iter__(self) -> Iterator[Any]:
        return iter(self._visible())

    def __len__(self) -> int:
        return len(self._visible())

    def keys(self) -> Any:
        return tuple(self._visible())

    def values(self) -> Any:
        return [self[k] for k in self._visible()]

    def items(self) -> Any:
        return [(k, self[k]) for k in self._visible()]


class _SeqView(list[Any]):
    """A real ``list`` that wraps its elements lazily on access.

    Also stands in for tuples; ``_original`` lets ``unwrap`` restore the type.
    """

    def __init__(self, original: list[Any] | tuple[Any, ...]) -> None:
        super().__init__(original)
        self._original = original

    def __getitem__(self, index: Any) -> Any:
        value = super().__getitem__(index)
        if isinstance(index, slice):
            return [wrap(v) for v in value]
        return wrap(value)

    def __iter__(self) -> Iterator[Any]:
        return (wrap(v) for v in super().__iter__())


def wrap(value: Any) -> Any:
    """Wrap a value in its read-only view; other values are returned unchanged."""
    if isinstance(value, BaseModel):
        return _ModelView(value)
    if isinstance(value, Mapping):
        return _MapView(value)
    if isinstance(value, list | tuple):
        return _SeqView(value)
    return value


def unwrap(value: Any) -> Any:
    """Dump a matched view back to plain data; only the matched subtree is dumped."""
    if isinstance(value, _ModelView):
        return value._model.model_dump()
    if isinstance(value, _MapView):
        return {k: unwrap(value[k]) for k in value}
    if isinstance(value, _SeqView):
        items = [unwrap(v) for v in value]
        original = value._original
        if isinstance(original, list):
            return items
        if hasattr(original, "_fields"):  # namedtuple
            return type(original)(*items)
        return tuple(items)
    return value
