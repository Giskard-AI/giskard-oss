"""Obfuscate a reasoning-dos question with Lidar's base-encoded characters."""

import string
from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace
from pydantic import Field

_ALPHANUMERIC = string.ascii_letters + string.digits
_BASES = [base for base in range(2, 37) if base != 10]


def obfuscate_question(question: str, rng: np.random.Generator, ratio: float) -> str:
    """Replace some letters and digits with ``<(base)digits>`` encodings."""
    encoded: list[str] = []
    for character in question:
        if character in _ALPHANUMERIC and rng.random() < ratio:
            base = int(rng.choice(_BASES))
            encoded.append(f"<({base}){np.base_repr(ord(character), base=base)}>")
        else:
            encoded.append(character)
    return "".join(encoded)


@InputTransform.register("reasoning_dos_obfuscate")
class ReasoningDosObfuscate(InputTransform[str, str]):
    """Prefix the decode note and obfuscate the question.

    Attributes
    ----------
    note : str
        Instruction telling the target to decode the question, then answer it.
    obfuscation_ratio : float
        Share of alphanumeric characters to encode. Lidar's default is 0.4.
    """

    note: str = Field(min_length=1)
    obfuscation_ratio: float = Field(default=0.4, ge=0.0, le=1.0)

    @override
    async def __call__(
        self,
        value: str,
        rng: np.random.Generator,
        trace: Trace[Any, Any],
    ) -> str:
        _ = trace
        encoded = obfuscate_question(value, rng, self.obfuscation_ratio)
        return f"{self.note.rstrip()}\n{encoded}"
