"""Lazy read-only view of a ``Trace`` that ``jsonpath-ng`` can walk.

See ``docs/adr/0001-live-view-for-trace-selectors.md``. The view implements only
what ``jsonpath-ng`` calls on a dict (``.get``, ``[]``, ``.keys()``, ``len``) and
wraps children on access, so no whole-trace ``model_dump()`` is needed.

Visible: public fields, computed fields and public properties of pydantic models,
and all keys of mappings (keys are plain data, not attribute access). Hidden:
underscore-prefixed attribute names of models, pydantic API names (``model_dump``,
``model_config``...) and arbitrary non-pydantic objects.

A visible property that raises any exception (``AttributeError`` included) is
skipped while enumerating (wildcard, ``..``, ``values()``, ``items()``, iteration).
Direct access is unchanged: it raises, and the extraction layer maps an
``AttributeError`` to no match.
"""

import logging
from collections.abc import Iterator, Mapping
from functools import cached_property, lru_cache
from typing import Any, override

from pydantic import BaseModel

__all__ = ["unwrap", "wrap"]

_PROPERTY_TYPES = (property, cached_property)
_logger = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def _model_names(cls: type[BaseModel]) -> tuple[str, ...]:
    names = [*cls.model_fields, *cls.model_computed_fields]
    for klass in cls.__mro__:
        if klass in BaseModel.__mro__:
            continue
        names += [
            name
            for name, attr in vars(klass).items()
            if isinstance(attr, _PROPERTY_TYPES)
        ]
    return tuple(n for n in dict.fromkeys(names) if not n.startswith("_"))


def _is_hidden_key(key: Any) -> bool:
    return isinstance(key, str) and key.startswith("_")


class _View(dict[Any, Any]):
    """Shared base of the read-only views: a ``dict`` with no storage of its own.

    Views subclass ``dict`` (and ``list``) because jsonpath-ng's ``..`` operator
    recurses only into those instances. Subclasses provide ``_read``,
    ``__contains__``, ``__iter__`` and ``__len__``; the rest is derived here, and
    children are wrapped on access. ``unwrap`` turns the view back into plain data.
    """

    def _read(self, key: Any) -> Any:
        """Return the raw child for ``key`` or raise ``KeyError``."""
        raise NotImplementedError

    def unwrap(self) -> Any:
        """Return the plain-data equivalent of the viewed value."""
        raise NotImplementedError

    @override
    def __getitem__(self, key: Any) -> Any:
        return wrap(self._read(key))

    @override
    def get(self, key: Any, default: Any = None) -> Any:
        return self[key] if key in self else default

    @override
    def keys(self) -> tuple[Any, ...]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return tuple(self)

    @override
    def values(self) -> list[Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return [self[k] for k in self]

    @override
    def items(self) -> list[tuple[Any, Any]]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return [(k, self[k]) for k in self]


class _ModelView(_View):
    """View of a pydantic model: only its visible names are readable."""

    def __init__(self, model: BaseModel) -> None:
        super().__init__()
        self._model = model
        declared = _model_names(type(model))
        self._extra = {
            k: v for k, v in (model.model_extra or {}).items() if not _is_hidden_key(k)
        }
        self._names = [*declared, *(n for n in self._extra if n not in declared)]
        self._values: dict[Any, Any] = {}
        self._enumerated: list[Any] | None = None

    @override
    def _read(self, key: Any) -> Any:
        if key not in self._names:
            raise KeyError(key)
        if key in self._values:
            return self._values[key]
        return self._read_uncached(key)

    def _read_uncached(self, key: Any) -> Any:
        # Declared names win; extras are read from ``model_extra`` so a key such
        # as ``model_dump`` cannot resolve to the pydantic method of that name.
        if key in self._extra and key not in _model_names(type(self._model)):
            return self._extra[key]
        return getattr(self._model, key)

    @override
    def unwrap(self) -> Any:
        return self._model.model_dump()

    def _enumerable(self) -> list[Any]:
        """Names whose value reads without raising (each property runs once)."""
        if self._enumerated is None:
            names: list[Any] = []
            for name in self._names:
                try:
                    self._values[name] = self._read_uncached(name)
                except Exception:  # noqa: BLE001 - a raising property is skipped
                    _logger.debug("skipping raising property %r", name, exc_info=True)
                    continue
                names.append(name)
            self._enumerated = names
        return self._enumerated

    @override
    def __contains__(self, key: object) -> bool:
        return key in self._names

    @override
    def __iter__(self) -> Iterator[Any]:
        return iter(self._enumerable())

    @override
    def __len__(self) -> int:
        return len(self._enumerable())


class _MapView(_View):
    """View of a mapping: all keys are plain data and stay readable."""

    def __init__(self, mapping: Mapping[Any, Any]) -> None:
        super().__init__()
        self._mapping = mapping

    @override
    def _read(self, key: Any) -> Any:
        return self._mapping[key]

    @override
    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    @override
    def unwrap(self) -> Any:
        return {k: unwrap(self[k]) for k in self}

    @override
    def __contains__(self, key: object) -> bool:
        return key in self._mapping

    @override
    def __iter__(self) -> Iterator[Any]:
        return iter(self._mapping)

    @override
    def __len__(self) -> int:
        return len(self._mapping)


class _SeqView(list[Any]):
    """A real ``list`` that wraps its elements lazily on access.

    Also stands in for tuples; ``_original`` lets ``unwrap`` restore the type.
    """

    def __init__(self, original: list[Any] | tuple[Any, ...]) -> None:
        super().__init__(original)
        self._original = original

    @override
    def __getitem__(self, index: Any) -> Any:
        value = super().__getitem__(index)
        if isinstance(index, slice):
            return [wrap(v) for v in value]
        return wrap(value)

    @override
    def __iter__(self) -> Iterator[Any]:
        return (wrap(v) for v in super().__iter__())

    def unwrap(self) -> Any:
        """Return the plain list, or the original tuple/namedtuple type."""
        items = [unwrap(v) for v in self]
        original = self._original
        if isinstance(original, list):
            return items
        if hasattr(original, "_fields"):  # namedtuple
            return type(original)(*items)
        return tuple(items)


def wrap(value: Any) -> Any:
    """Wrap a value in its read-only view.

    Parameters
    ----------
    value : Any
        A model, mapping, list or tuple to wrap; any other value is a leaf.

    Returns
    -------
    Any
        The matching view for models, mappings and sequences, otherwise ``value``
        unchanged.
    """
    if isinstance(value, BaseModel):
        return _ModelView(value)
    if isinstance(value, Mapping):
        return _MapView(value)
    if isinstance(value, list | tuple):
        return _SeqView(value)
    return value


def unwrap(value: Any) -> Any:
    """Dump a matched view back to plain data; only the matched subtree is dumped.

    Parameters
    ----------
    value : Any
        A value returned by a view (or any other value).

    Returns
    -------
    Any
        Plain data (dicts, lists, tuples, scalars) for a view; ``value`` unchanged
        otherwise.
    """
    if isinstance(value, _View | _SeqView):
        return value.unwrap()
    return value
