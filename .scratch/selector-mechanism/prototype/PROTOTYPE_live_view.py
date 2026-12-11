"""PROTOTYPE, throwaway. Question: can the existing jsonpath-ng `*_key` paths walk the
live Trace (no model_dump), with plain @property values visible and underscore/API
names hidden? Run: uv run python .scratch/selector-mechanism/prototype/PROTOTYPE_live_view.py
"""

import asyncio
import time
from collections.abc import Mapping
from functools import cached_property
from typing import Any

from jsonpath_ng import parse
from pydantic import BaseModel

from giskard.checks import Trace
from giskard.checks.core.extraction import resolve as old_resolve
from giskard.checks.core.interaction import Interaction


# ---------------------------------------------------------------- the prototype
def _visible(cls: type, name: str) -> bool:
    """Public data on a model: field, computed field, or own @property. Not pydantic API."""
    if name.startswith("_"):
        return False
    return (
        name in cls.model_fields
        or name in cls.model_computed_fields
        or any(
            isinstance(vars(k).get(name), property | cached_property)
            for k in cls.__mro__
            if k not in BaseModel.__mro__
        )
    )


def wrap(v: Any) -> Any:
    if isinstance(v, BaseModel):
        return ModelView(v)
    if isinstance(v, Mapping):
        return MapView(v)
    if isinstance(v, list | tuple):
        return SeqView(v)
    return v


class ModelView(Mapping):
    """What jsonpath-ng needs from a dict: .get / [] / .keys(); nothing else."""

    def __init__(self, m: BaseModel):
        self._m = m

    def _names(self):
        cls = type(self._m)
        names = [n for n in cls.model_fields if _visible(cls, n)]
        names += [n for n in cls.model_computed_fields if _visible(cls, n)]
        names += [
            n
            for k in cls.__mro__
            if k not in BaseModel.__mro__
            for n, a in vars(k).items()
            if isinstance(a, property | cached_property) and _visible(cls, n)
        ]
        names += [n for n in (self._m.model_extra or {}) if not n.startswith("_")]
        return list(dict.fromkeys(names))

    def __getitem__(self, k):
        if k not in self._names():
            raise KeyError(k)
        return wrap(getattr(self._m, k))

    def __iter__(self):
        return iter(self._names())

    def __len__(self):
        return len(self._names())


class MapView(Mapping):
    def __init__(self, m: Mapping):
        self._m = m

    def __getitem__(self, k):
        if isinstance(k, str) and k.startswith("_"):
            raise KeyError(k)
        return wrap(self._m[k])

    def __iter__(self):
        return (k for k in self._m if not (isinstance(k, str) and k.startswith("_")))

    def __len__(self):
        return len(self._m)


class SeqView(list):
    """A real list (ext filters / Descendants check isinstance(list)) that wraps lazily."""

    def __init__(self, s):
        super().__init__(s)  # shallow copy of references only, no deep dump

    def __getitem__(self, i):
        v = super().__getitem__(i)
        return [wrap(x) for x in v] if isinstance(i, slice) else wrap(v)

    def __iter__(self):
        return (wrap(x) for x in super().__iter__())


def unwrap(v: Any) -> Any:
    """Dump only the matched leaf subtree (not the whole trace)."""
    if isinstance(v, ModelView):
        return v._m.model_dump()
    if isinstance(v, MapView):
        return {k: unwrap(v[k]) for k in v}
    if isinstance(v, SeqView):
        return [unwrap(x) for x in v]
    return v


def new_resolve(trace: Trace, key: str):
    matches = parse(key).find({"trace": ModelView(trace)})
    return [unwrap(m.value) for m in matches]


# ---------------------------------------------------------------- demo
class MyTrace(Trace):
    @property
    def last_outputs(self):  # plain property: NOT a computed_field, not in model_dump
        return self.interactions[-1].outputs if self.interactions else None

    @property
    def _secret(self):
        return "hidden"


def build(n: int, size: int = 0) -> MyTrace:
    ints = [
        Interaction(
            inputs=f"q{i}",
            outputs={"text": f"a{i}" + "x" * size, "role": "a" if i % 2 else "b"},
            metadata={"i": i},
        )
        for i in range(n)
    ]
    return asyncio.run(MyTrace.from_interactions(*ints))


def show(label: str, fn):
    try:
        print(f"  {label:<44} -> {fn()!r}"[:150])
    except Exception as e:  # noqa: BLE001
        print(f"  {label:<44} !! {type(e).__name__}: {e}"[:150])


t = build(4)
print("== 1. parity with today's resolve (dump-based) ==")
for key in [
    "trace.last.outputs",
    "trace.last.outputs.text",
    "trace.interactions[0].inputs",
    "trace.interactions[*].outputs.text",
    "trace.interactions[-1].metadata.i",
    "trace.interactions[1:3].inputs",
    "trace.nope.x",
]:
    old = old_resolve(t, key)
    new = new_resolve(t, key)
    old_l = old if isinstance(old, list) else ([] if "NoMatch" in repr(old) else [old])
    print(f"  {key:<40} parity={'OK ' if old_l == new else 'DIFF'} new={new}"[:140])

print("== 2. what the dump could not do ==")
show(
    "trace.last_outputs (plain @property)", lambda: new_resolve(t, "trace.last_outputs")
)
show("old resolve of same", lambda: old_resolve(t, "trace.last_outputs"))

print("== 3. hidden surface (want: empty / error) ==")
for key in [
    "trace._secret",
    "trace.__class__",
    "trace.model_dump",
    "trace.model_config",
    "trace.interactions[0].__dict__",
    "trace.interactions[0].metadata._x",
]:
    show(key, lambda key=key: new_resolve(t, key))

print("== 4. wildcard over model fields (sees properties?) ==")
show(
    "trace.*",
    lambda: [
        type(x).__name__ if not isinstance(x, list) else "list"
        for x in new_resolve(t, "trace.*")
    ],
)
show("keys of trace view", lambda: list(ModelView(t)))

print("== 5. filters: core parser vs jsonpath_ng.ext on the view ==")
from jsonpath_ng.ext import parse as eparse  # noqa: E402

show(
    "core  [?role=='a']",
    lambda: parse("trace.interactions[?(@.outputs.role=='a')].inputs").find(
        {"trace": ModelView(t)}
    ),
)
show(
    "ext   [?role=='a']",
    lambda: [
        m.value
        for m in eparse("trace.interactions[?(@.outputs.role=='a')].inputs").find(
            {"trace": ModelView(t)}
        )
    ],
)

print("== 6. cost: 300 interactions x 20KB, 200 lookups of trace.last.outputs.text ==")
big = build(300, 20_000)
K = "trace.last.outputs.text"
P = parse(K)


def timeit(name, fn):
    s = time.perf_counter()
    for _ in range(200):
        fn()
    print(f"  {name:<34} {(time.perf_counter() - s) / 200 * 1000:8.3f} ms/lookup")


timeit("parse(key) only (both pay this)", lambda: parse(K))
timeit("old: model_dump + find (no parse)", lambda: P.find({"trace": big.model_dump()}))
timeit("new: live view + find (no parse)", lambda: P.find({"trace": ModelView(big)}))
timeit("old resolve() end to end", lambda: old_resolve(big, K))
timeit("new_resolve() end to end", lambda: new_resolve(big, K))
