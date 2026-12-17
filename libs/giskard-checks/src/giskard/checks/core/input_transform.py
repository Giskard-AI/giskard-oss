from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

import numpy as np
from giskard.checks.utils.injectable import ValueGenerator
from giskard.core import Discriminated, discriminated_base
from pydantic import ConfigDict, Field, TypeAdapter, field_validator

from .input_generator import InputGenerator
from .types import GeneratorType

if TYPE_CHECKING:
    from .interaction import Trace


@discriminated_base
class InputTransform(Discriminated):
    """Base class for transforms applied to an input text before it is sent.

    Subclasses register with ``@InputTransform.register("kind")`` and carry
    their parameters as pydantic fields. ``rng`` serves randomized transforms;
    ``trace`` lets a transform read e.g. ``trace.annotations``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
    ) -> str:
        raise NotImplementedError

    def __or__(self, other: "InputTransform") -> "Pipe":
        if not isinstance(other, InputTransform):
            return NotImplemented
        left = self.steps if isinstance(self, Pipe) else [self]
        right = other.steps if isinstance(other, Pipe) else [other]
        return Pipe(steps=[*left, *right])

    def __ror__(self, inputs: Any) -> "Transformed[Any]":
        # ``dict``/``set`` define ``__or__`` themselves, so they never reach here.
        return Transformed(inputs=inputs, transform=self)


@InputTransform.register("pipe")
class Pipe(InputTransform):
    """Run ``steps`` in order, feeding each output to the next."""

    steps: list[InputTransform]

    @override
    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
    ) -> str:
        for step in self.steps:
            text = await step(text, rng, trace)
        return text


@InputTransform.register("template")
class Template(InputTransform):
    """Fill ``{text}`` in ``template`` with the input."""

    template: str

    @override
    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
    ) -> str:
        return self.template.format(text=text)


@InputGenerator.register("transformed")
class Transformed[TraceType: "Trace"](InputGenerator[TraceType]):  # pyright: ignore[reportMissingTypeArgument]
    """Send ``inputs`` through ``transform``; the trace records the transformed text.

    ``inputs`` takes whatever ``Interact.inputs`` takes. ``transform`` may be a
    registered kind name (``"base64"``) for a parameterless transform. ``seed``
    seeds the rng, restarted on every call of the generator.
    """

    inputs: (
        InputGenerator[TraceType]
        | GeneratorType[[], str, None]
        | GeneratorType[[TraceType], str, TraceType]
    ) = Field(..., description="The inputs to transform (str only).")
    transform: InputTransform
    seed: int | None = None

    @field_validator("transform", mode="before")
    @classmethod
    def _resolve_kind_shorthand(cls, value: object) -> object:
        if isinstance(value, str):
            return TypeAdapter(InputTransform).validate_python({"kind": value})
        return value

    def __or__(self, other: InputTransform) -> "Transformed[TraceType]":
        if not isinstance(other, InputTransform):
            return NotImplemented
        return self.model_copy(update={"transform": self.transform | other})

    @override
    async def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        if input_type not in (None, str):
            raise TypeError(
                f"Transformed only supports str inputs, got {input_type.__name__}."
            )
        rng = np.random.default_rng(self.seed)
        generator = await cast(
            ValueGenerator[..., str, TraceType],
            ValueGenerator(self.inputs, {"trace", "input_type"}),
        )(trace=trace, input_type=input_type)
        try:
            text = await anext(generator)
            while True:
                if not isinstance(text, str):
                    raise TypeError(
                        f"Transformed only supports str inputs, got {type(text).__name__}."
                    )
                trace = yield await self.transform(text, rng, trace)
                text = await generator.asend(trace)
        except StopAsyncIteration:
            return
        finally:
            await generator.aclose()
