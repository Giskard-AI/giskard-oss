from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import TYPE_CHECKING, Any, ClassVar, cast, overload

from giskard.core import Discriminated, discriminated_base
from pydantic import BaseModel, ConfigDict

from ..utils.injectable import ValueGenerator
from .types import GeneratorType

if TYPE_CHECKING:
    from .interaction import Trace


@discriminated_base
class InputGenerator[TraceType: "Trace"](Discriminated):  # pyright: ignore[reportMissingTypeArgument]
    """Base class for input generators.

    Subclasses should be registered using the @InputGenerator.register("kind")
    decorator to enable polymorphic serialization and deserialization.

    Unknown fields are rejected (``extra="forbid"``), matching ``Check``.
    Input generators are nested inside ``Interact.inputs`` in persisted
    scenario JSON, so without this pydantic silently drops unrecognized keys:
    a scenario writing ``max_step`` instead of ``max_steps`` would silently
    fall back to the default turn limit instead of the configured one.
    """

    # Rationale and the subclass rule: see ``Discriminated`` in giskard-core.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    @overload
    def __call__(
        self, trace: TraceType, input_type: type[str] | None = None
    ) -> AsyncGenerator[str, TraceType]: ...
    @overload
    def __call__[T: BaseModel](
        self, trace: TraceType, input_type: type[T]
    ) -> AsyncGenerator[T, TraceType]: ...
    @overload
    def __call__[T](
        self, trace: TraceType, input_type: type[T]
    ) -> AsyncGenerator[T, TraceType]: ...
    def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        raise NotImplementedError


type InputsSource[T, TraceType: "Trace[Any, Any]"] = (
    InputGenerator[TraceType]
    | GeneratorType[[], T, None]
    | GeneratorType[[TraceType], T, TraceType]
)
"""What ``Interact.inputs`` accepts: an input generator, a static value, or a
(generator) callable yielding ``T``, optionally taking the trace."""


async def transform_inputs[InT, OutT, TraceType: "Trace[Any, Any]"](
    inputs: InputsSource[InT, TraceType],
    transform: Callable[[InT, TraceType], Awaitable[OutT]],
    trace: TraceType,
) -> AsyncGenerator[OutT, TraceType]:
    """Apply ``transform`` to each value of ``inputs``, forwarding traces down.

    Each trace the caller sends back is passed to ``inputs``, so a trace-aware
    source sees every interaction. Only a read from ``inputs`` may end the loop:
    a ``StopAsyncIteration`` raised by ``transform`` surfaces.
    """
    source = await cast(
        ValueGenerator[..., InT, TraceType],
        ValueGenerator(inputs, {"trace", "input_type"}),
    )(trace=trace, input_type=None)
    try:
        try:
            value = await anext(source)
        except StopAsyncIteration:
            return
        while True:
            trace = yield await transform(value, trace)
            try:
                value = await source.asend(trace)
            except StopAsyncIteration:
                return
    finally:
        await source.aclose()
