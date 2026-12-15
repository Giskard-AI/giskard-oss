"""PROTOTYPE: @selectable property decorator; computed_field keeps stock semantics.

Selectable properties are plain properties, absent from normal dumps, added to
``model_dump(context={"select": True})``. A raising one is skipped.
"""
import timeit
from functools import cache
from typing import Any
from pydantic import (BaseModel, SerializationInfo, SerializerFunctionWrapHandler,
                      TypeAdapter, computed_field, model_serializer)

_ANY = TypeAdapter(Any)

class selectable(property):  # noqa: N801 - decorator, marks a property as selector-visible
    pass

@cache
def _selectable_names(cls: type) -> tuple[str, ...]:
    return tuple(n for k in cls.__mro__ for n, a in vars(k).items()
                 if isinstance(a, selectable) and not n.startswith("_"))

class Selectable(BaseModel):
    @model_serializer(mode="wrap")
    def _ser(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        d = handler(self)
        if (info.context or {}).get("select"):
            for n in _selectable_names(type(self)):
                try:
                    d[n] = _ANY.dump_python(getattr(self, n), context=info.context)
                except Exception:  # noqa: BLE001 - raising property is skipped
                    pass
        return d

class Inter(Selectable, frozen=True):
    inputs: str
    outputs: str
    metadata: dict[str, Any] = {}
    @computed_field  # stock: always dumped, untouched
    @property
    def n_chars(self) -> int:
        return len(self.outputs)
    @selectable
    def shout(self) -> str:
        return self.outputs.upper()
    @selectable
    def boom(self) -> str:
        raise ValueError("boom")

class Tr(Selectable, frozen=True):
    interactions: list[Inter]
    @selectable
    def last(self) -> Inter | None:
        return self.interactions[-1] if self.interactions else None

t = Tr(interactions=[Inter(inputs="q", outputs="a")])
print("default:", t.model_dump())
print("select :", t.model_dump(context={"select": True}))

for n in (3, 50, 500):
    its = [Inter(inputs="q"*20, outputs="a"*20, metadata={"k": list(range(10))}) for _ in range(n)]
    t = Tr(interactions=its)
    f = {"default (LLM)": lambda: t.model_dump(), "select": lambda: t.model_dump(context={"select": True})}
    print(n, {k: f"{timeit.timeit(v, number=100)/100*1e3:.3f}ms" for k, v in f.items()})
