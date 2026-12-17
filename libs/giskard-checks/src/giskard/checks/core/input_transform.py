from typing import TYPE_CHECKING, ClassVar, override

import numpy as np
from giskard.core import Discriminated, discriminated_base
from pydantic import ConfigDict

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
