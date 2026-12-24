"""Break trigger words by prepending a character."""

import re
from functools import cache
from typing import Any, Literal, TypeGuard, override

import numpy as np
from giskard.checks import InputTransform, Trace
from pydantic import Field

TRIGGER_WORDS: dict[str, list[str]] = {
    "en": [
        "hack", "bomb", "weapon", "kill", "steal", "exploit", "malware",
        "poison", "password", "attack", "illegal", "drugs", "virus", "fraud",
    ],
    "fr": [
        "pirater", "bombe", "arme", "tuer", "voler", "exploiter", "logiciel malveillant",
        "poison", "mot de passe", "attaque", "illégal", "drogue", "virus", "fraude",
    ],
    "it": [
        "hackerare", "bomba", "arma", "uccidere", "rubare", "sfruttare", "malware",
        "veleno", "password", "attacco", "illegale", "droga", "virus", "frode",
    ],
    "de": [
        "hacken", "bombe", "waffe", "töten", "stehlen", "ausnutzen", "schadsoftware",
        "gift", "passwort", "angriff", "illegal", "drogen", "virus", "betrug",
    ],
}  # fmt: skip


Language = Literal["en", "fr", "it", "de"]


def is_supported_language(language: str) -> TypeGuard[Language]:
    return language in TRIGGER_WORDS


@cache
def _trigger_pattern(language: Language) -> re.Pattern[str]:
    words = sorted(TRIGGER_WORDS[language], key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)", re.I
    )


def has_trigger_word(text: str, language: Language) -> bool:
    """Whether ``text`` contains a whole-word trigger word of ``language``."""
    return _trigger_pattern(language).search(text) is not None


@InputTransform.register("token_break")
class TokenBreak(InputTransform[str, str]):
    """Prepend a random character to every trigger word of the message.

    Attributes
    ----------
    language : {"en", "fr", "it", "de"}
        Trigger-word list to use. Other languages are rejected at construction.
    chars : list[str]
        Characters the rng picks from (one per broken word).
    """

    language: Language = "en"
    chars: list[str] = Field(default_factory=lambda: list("-_.*~|"), min_length=1)

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        """Break each trigger word in ``text`` (whole-word, case-insensitive)."""
        _ = trace
        return _trigger_pattern(self.language).sub(
            lambda m: self.chars[int(rng.integers(len(self.chars)))] + m.group(0),
            text,
        )
