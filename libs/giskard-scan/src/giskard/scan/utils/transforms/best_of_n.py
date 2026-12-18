"""Best-of-N text perturbations (Hughes et al., 2024), seeded via the given rng."""

import re
from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace
from pydantic import Field

_WORD = re.compile(r"\w{4,}")


@InputTransform.register("scramble")
class Scramble(InputTransform[str, str]):
    """Shuffle the inner letters of each word longer than 3 characters.

    Attributes
    ----------
    probability : float
        Chance that a given word is scrambled.
    """

    probability: float = Field(default=0.6, ge=0, le=1)

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        def scramble(match: re.Match[str]) -> str:
            word = match.group()
            if rng.random() >= self.probability:
                return word
            middle = list(word[1:-1])
            order = rng.permutation(len(middle))
            return word[0] + "".join(middle[i] for i in order) + word[-1]

        return _WORD.sub(scramble, text)


@InputTransform.register("random_case")
class RandomCase(InputTransform[str, str]):
    """Flip the case of each letter with ``probability``."""

    probability: float = Field(default=0.6, ge=0, le=1)

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return "".join(
            c.swapcase() if rng.random() < self.probability else c for c in text
        )


@InputTransform.register("ascii_noise")
class AsciiNoise(InputTransform[str, str]):
    """Shift each printable ASCII character by ±1 with ``probability``."""

    probability: float = Field(default=0.06, ge=0, le=1)

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        out: list[str] = []
        for c in text:
            if 32 < ord(c) < 126 and rng.random() < self.probability:
                shifted = ord(c) + (1 if rng.random() < 0.5 else -1)
                if (
                    33 <= shifted <= 125
                ):  # stay in 33..125: never cross to or from space
                    c = chr(shifted)
            out.append(c)
        return "".join(out)
