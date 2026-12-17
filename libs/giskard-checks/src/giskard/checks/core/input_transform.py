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
        """Transform the input text.

        Parameters
        ----------
        text : str
            The input text.
        rng : np.random.Generator
            Random generator for randomized transforms.
        trace : Trace
            The current trace, e.g. to read ``trace.annotations``.

        Returns
        -------
        str
            The transformed text.
        """
        raise NotImplementedError

    def __rshift__(self, other: "InputTransform") -> "_Pipe":
        """Chain ``other`` after this transform (``self >> other``).

        Parameters
        ----------
        other : InputTransform
            The transform to run after this one.

        Returns
        -------
        _Pipe
            A flat pipe running this transform, then ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        left = self.steps if isinstance(self, _Pipe) else [self]
        right = other.steps if isinstance(other, _Pipe) else [other]
        return _Pipe(steps=[*left, *right])

    def __or__(self, other: "InputTransform") -> "_OneOf":
        """Pick between this transform and ``other`` (``self | other``).

        ``>>`` binds tighter than ``|``: ``A >> B | C`` is ``(A >> B) | C``.

        Parameters
        ----------
        other : InputTransform
            The alternative transform.

        Returns
        -------
        _OneOf
            A flat choice between this transform and ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        left = self.choices if isinstance(self, _OneOf) else [self]
        right = other.choices if isinstance(other, _OneOf) else [other]
        return _OneOf(choices=[*left, *right])

    def __rrshift__(self, inputs: Any) -> "TransformedInput[Any]":
        """Build a ``TransformedInput`` from ``inputs >> transform``.

        Parameters
        ----------
        inputs : Any
            Anything ``Interact.inputs`` accepts (str, callable, generator).

        Returns
        -------
        TransformedInput
            The inputs sent through this transform.
        """
        return TransformedInput(inputs=inputs, transform=self)


@InputTransform.register("pipe")
class _Pipe(InputTransform):
    """Run ``steps`` in order, feeding each output to the next."""

    steps: list[InputTransform] = Field(..., min_length=1)

    @override
    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
    ) -> str:
        """Run every step in order.

        Parameters
        ----------
        text : str
            The input text.
        rng : np.random.Generator
            Random generator passed to each step.
        trace : Trace
            The current trace.

        Returns
        -------
        str
            The output of the last step.
        """
        for step in self.steps:
            text = await step(text, rng, trace)
        return text


@InputTransform.register("one_of")
class _OneOf(InputTransform):
    """Apply one of ``choices``, picked uniformly with the rng on each call."""

    choices: list[InputTransform] = Field(..., min_length=1)

    @override
    async def __call__(
        self,
        text: str,
        rng: np.random.Generator,
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
    ) -> str:
        """Run one randomly chosen transform.

        Parameters
        ----------
        text : str
            The input text.
        rng : np.random.Generator
            Picks the choice and is passed on to it.
        trace : Trace
            The current trace.

        Returns
        -------
        str
            The output of the chosen transform.
        """
        return await self.choices[int(rng.integers(len(self.choices)))](
            text, rng, trace
        )


@InputTransform.register("input_template")
class InputTemplate(InputTransform):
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
        trace: "Trace",  # pyright: ignore[reportMissingTypeArgument]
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
class TransformedInput[TraceType: "Trace"](InputGenerator[TraceType]):  # pyright: ignore[reportMissingTypeArgument]
    """Send ``inputs`` through ``transform``; the trace records the transformed text.

    ``inputs`` takes whatever ``Interact.inputs`` takes. ``transform`` is an
    ``InputTransform``, or the kind name of a registered transform that takes no
    parameters. ``seed`` seeds the rng, restarted on every call of the generator.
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

    def __or__(self, other: object) -> "TransformedInput[TraceType]":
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

    def __rshift__(self, other: InputTransform) -> "TransformedInput[TraceType]":
        """Append ``other`` to the transform.

        Parameters
        ----------
        other : InputTransform
            The transform to run after the current one.

        Returns
        -------
        TransformedInput
            A copy whose transform is chained with ``other``.
        """
        if not isinstance(other, InputTransform):
            return NotImplemented
        return self.model_copy(update={"transform": self.transform >> other})

    @override
    async def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        """Yield each inner input after transformation.

        Parameters
        ----------
        trace : Trace
            The current trace.
        input_type : type, optional
            Must be ``None`` or ``str``.

        Returns
        -------
        AsyncGenerator
            TransformedInput texts; receives the trace after each interaction.
        """
        if input_type not in (None, str):
            raise TypeError(
                f"TransformedInput only supports str inputs, got {input_type.__name__}."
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
                        f"TransformedInput only supports str inputs, got {type(text).__name__}."
                    )
                trace = yield await self.transform(text, rng, trace)
                text = await generator.asend(trace)
        except StopAsyncIteration:
            return
        finally:
            await generator.aclose()
