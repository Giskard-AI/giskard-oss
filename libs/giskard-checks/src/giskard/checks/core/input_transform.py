from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

import numpy as np
from giskard.checks.utils.injectable import ValueGenerator
from giskard.core import Discriminated, discriminated_base
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from .input_generator import InputGenerator, InputsSource
from .interaction.interact import _dump_inputs, _escape_static_dict, _load_inputs

if TYPE_CHECKING:
    from .interaction import Trace


@discriminated_base
class InputTransform[InT, OutT](Discriminated):
    """Base class for transforms applied to an input before it is sent.

    ``InT`` is the type the transform consumes and ``OutT`` the type it
    produces (e.g. ``InputTransform[int, str]``).

    Subclasses register with ``@InputTransform.register("kind")`` and carry
    their parameters as pydantic fields. ``rng`` serves randomized transforms;
    ``trace`` lets a transform read e.g. ``trace.annotations``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    async def __call__(
        self,
        value: InT,
        rng: np.random.Generator,
        trace: "Trace[Any, Any]",
    ) -> OutT:
        """Transform the input value.

        Parameters
        ----------
        value : InT
            The input value.
        rng : np.random.Generator
            Random generator for randomized transforms.
        trace : Trace
            The current trace, e.g. to read ``trace.annotations``.

        Returns
        -------
        OutT
            The transformed value.
        """
        raise NotImplementedError

    def __rshift__[NextT](
        self, other: "InputTransform[OutT, NextT]"
    ) -> "_Pipe[InT, NextT]":
        """Chain ``other`` after this transform (``self >> other``).

        Parameters
        ----------
        other : InputTransform[OutT, NextT]
            The transform to run after this one.

        Returns
        -------
        _Pipe[InT, NextT]
            A flat pipe running this transform, then ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        left = self.steps if isinstance(self, _Pipe) else [self]
        right = other.steps if isinstance(other, _Pipe) else [other]
        return _Pipe(steps=[*left, *right])

    def __or__[OtherOutT](
        self, other: "InputTransform[InT, OtherOutT]"
    ) -> "_OneOf[InT, OutT | OtherOutT]":
        """Pick between this transform and ``other`` (``self | other``).

        ``>>`` binds tighter than ``|``: ``A >> B | C`` is ``(A >> B) | C``.

        Parameters
        ----------
        other : InputTransform[InT, OtherOutT]
            The alternative transform; it must accept the same input type.

        Returns
        -------
        _OneOf[InT, OutT | OtherOutT]
            A flat choice between this transform and ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        left = self.choices if isinstance(self, _OneOf) else [self]
        right = other.choices if isinstance(other, _OneOf) else [other]
        return _OneOf(choices=[*left, *right])

    def __rrshift__[TraceType: "Trace[Any, Any]"](
        self, inputs: InputsSource[InT, TraceType]
    ) -> "TransformedInput[InT, OutT, TraceType]":
        """Build a ``TransformedInput`` from ``inputs >> transform``.

        Parameters
        ----------
        inputs : InT | callable | generator | InputGenerator
            Anything ``Interact.inputs`` accepts, yielding ``InT``.

        Returns
        -------
        TransformedInput[InT, OutT, TraceType]
            The inputs sent through this transform.
        """
        return TransformedInput(inputs=_escape_static_dict(inputs), transform=self)


@InputTransform.register("pipe")
class _Pipe[InT, OutT](InputTransform[InT, OutT]):
    """Run ``steps`` in order, feeding each output to the next.

    Only the first step's input and the last step's output are known statically,
    so the intermediate steps are typed ``Any``; ``>>`` checks each link.
    """

    steps: list[InputTransform[Any, Any]] = Field(..., min_length=1)

    @override
    async def __call__(
        self,
        value: InT,
        rng: np.random.Generator,
        trace: "Trace[Any, Any]",
    ) -> OutT:
        """Run every step in order.

        Parameters
        ----------
        value : InT
            The input value.
        rng : np.random.Generator
            Random generator passed to each step.
        trace : Trace
            The current trace.

        Returns
        -------
        OutT
            The output of the last step.
        """
        result: Any = value
        for step in self.steps:
            result = await step(result, rng, trace)
        return result


@InputTransform.register("one_of")
class _OneOf[InT, OutT](InputTransform[InT, OutT]):
    """Apply one of ``choices``, picked uniformly with the rng on each call.

    ``OutT`` is the union of the choices' outputs, which a list can't express,
    so choices are typed ``Any`` here; ``|`` checks that they share ``InT``.
    """

    choices: list[InputTransform[InT, Any]] = Field(..., min_length=1)

    @override
    async def __call__(
        self,
        value: InT,
        rng: np.random.Generator,
        trace: "Trace[Any, Any]",
    ) -> OutT:
        """Run one randomly chosen transform.

        Parameters
        ----------
        value : InT
            The input value.
        rng : np.random.Generator
            Picks the choice and is passed on to it.
        trace : Trace
            The current trace.

        Returns
        -------
        OutT
            The output of the chosen transform.
        """
        return await self.choices[int(rng.integers(len(self.choices)))](
            value, rng, trace
        )


@InputTransform.register("str_input_template")
class StrInputTemplate(InputTransform[str, str]):
    """Fill ``{text}`` in ``template`` with the input."""

    template: str

    @field_validator("template")
    @classmethod
    def _require_placeholder(cls, value: str) -> str:
        if "{text}" not in value:
            raise ValueError("template must contain the `{text}` placeholder")
        return value

    @override
    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace[Any, Any]",
    ) -> str:
        """Fill ``{text}`` in the template.

        Parameters
        ----------
        text : str
            The input text.
        rng : np.random.Generator
            Unused.
        trace : Trace
            Unused.

        Returns
        -------
        str
            The filled template. Other braces are left untouched.
        """
        return self.template.replace("{text}", text)


@InputGenerator.register("transformed_input")
class TransformedInput[InT, OutT, TraceType: "Trace[Any, Any]"](
    InputGenerator[TraceType]
):
    """Send ``inputs`` through ``transform``; the trace records the transformed value.

    ``inputs`` takes whatever ``Interact.inputs`` takes, yielding ``InT``.
    ``transform`` is an ``InputTransform[InT, OutT]``. ``seed`` seeds the rng,
    restarted on every call of the generator.
    """

    inputs: InputsSource[InT, TraceType] = Field(
        ..., description="The inputs to transform."
    )
    transform: InputTransform[InT, OutT]
    seed: int | None = None

    @field_serializer("inputs", mode="wrap")
    def _escape_static_dict_inputs(self, value: Any, handler: Any) -> Any:
        return _dump_inputs(value, handler)

    @field_validator("inputs", mode="wrap")
    @classmethod
    def _unescape_static_dict_inputs(cls, value: Any, handler: Any) -> Any:
        return _load_inputs(value, handler)

    def __or__(self, other: object) -> "TransformedInput[InT, OutT, TraceType]":
        """Reject ``inputs >> A | B``: ``>>`` binds tighter than ``|``.

        Raises
        ------
        TypeError
            Always, with a hint to parenthesize the choice.
        """
        raise TypeError(
            "`|` cannot follow `inputs >> transform` (`>>` binds tighter than `|`). "
            "Parenthesize the choice: `inputs >> (A | B)`."
        )

    def __rshift__[NextT](
        self, other: InputTransform[OutT, NextT]
    ) -> "TransformedInput[InT, NextT, TraceType]":
        """Append ``other`` to the transform.

        Parameters
        ----------
        other : InputTransform[OutT, NextT]
            The transform to run after the current one.

        Returns
        -------
        TransformedInput[InT, NextT, TraceType]
            A copy whose transform is chained with ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        return TransformedInput(
            inputs=_escape_static_dict(self.inputs),
            transform=self.transform >> other,
            seed=self.seed,
        )

    @override
    async def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        """Yield each inner input after transformation.

        Parameters
        ----------
        trace : Trace
            The current trace.
        input_type : type or None, optional
            The target's input type. The inner inputs are ``InT`` and are
            transformed unbound; a ``str`` result is then bound to a structured
            ``input_type`` the way ``DatasetInputGenerator`` does.

        Returns
        -------
        AsyncGenerator
            Transformed values; receives the trace after each interaction.
        """
        rng = np.random.default_rng(self.seed)
        generator = await cast(
            ValueGenerator[..., InT, TraceType],
            ValueGenerator(self.inputs, {"trace", "input_type"}),
        )(trace=trace, input_type=None)
        try:
            # Only reads from the inner generator may end the loop: a
            # StopAsyncIteration raised by the transform must surface.
            try:
                value = await anext(generator)
            except StopAsyncIteration:
                return
            while True:
                transformed = await self.transform(value, rng, trace)
                if (
                    isinstance(input_type, type)
                    and issubclass(input_type, BaseModel)
                    and isinstance(transformed, str)
                ):
                    from ..generators.dataset import DatasetInputGenerator

                    if not transformed:
                        raise ValueError(
                            "Transform returned empty text; cannot bind it to "
                            f"{input_type.__qualname__}"
                        )
                    bound = DatasetInputGenerator(prompt=transformed)(trace, input_type)
                    transformed = await anext(bound)
                    await bound.aclose()
                trace = yield transformed
                try:
                    value = await generator.asend(trace)
                except StopAsyncIteration:
                    return
        finally:
            await generator.aclose()
