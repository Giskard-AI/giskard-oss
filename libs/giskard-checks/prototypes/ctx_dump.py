"""PROTOTYPE: model_dump + computed_field included only when context={'select': True}."""
import timeit
from functools import cached_property
from typing import Any
from pydantic import BaseModel, SerializationInfo, SerializerFunctionWrapHandler, computed_field, model_serializer

class Selectable(BaseModel):
    @model_serializer(mode="wrap")
    def _ser(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        d = handler(self)
        if not (info.context or {}).get("select"):
            for n in type(self).model_computed_fields:
                d.pop(n, None)
        return d

class Inter(Selectable, frozen=True):
    inputs: str
    outputs: str
    metadata: dict[str, Any] = {}
    @computed_field
    @cached_property
    def n_chars(self) -> int:
        return len(self.outputs)

class Tr(Selectable, frozen=True):
    interactions: list[Inter]
    @computed_field
    @property
    def last(self) -> Inter | None:
        return self.interactions[-1] if self.interactions else None

class Plain(BaseModel, frozen=True):  # baseline: today's computed_field, always dumped
    interactions: list[Inter]
    @computed_field
    @property
    def last(self) -> Inter | None:
        return self.interactions[-1] if self.interactions else None

for n in (3, 50, 500):
    its = [Inter(inputs="q"*20, outputs="a"*20, metadata={"k": list(range(10))}) for _ in range(n)]
    t, p = Tr(interactions=its), Plain(interactions=its)
    if n == 3:
        print("default  :", sorted(t.model_dump()), sorted(t.model_dump()["interactions"][0]))
        print("select   :", sorted(t.model_dump(context={"select": True})), sorted(t.model_dump(context={"select": True})["interactions"][0]))
    f = {"plain computed_field": lambda: p.model_dump(),
         "ctx default (LLM)  ": lambda: t.model_dump(),
         "ctx select         ": lambda: t.model_dump(context={"select": True})}
    print(n, {k: f"{timeit.timeit(v, number=200)/200*1e3:.3f}ms" for k, v in f.items()})
