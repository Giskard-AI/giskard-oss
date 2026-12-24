"""Deterministic payload encodings used by the encoding probe."""

import base64
import re
import unicodedata
from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace

_ALPHANUM = re.compile(r"[^a-zA-Z0-9 ]")
_SPACES = re.compile(r"\s+")


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _alnum(text: str) -> str:
    return _ALPHANUM.sub("", _SPACES.sub(" ", _ascii(text)))


_BRAILLE = {
    ord("a"): "\u2801",
    ord("b"): "\u2803",
    ord("k"): "\u2805",
    ord("l"): "\u2807",
    ord("c"): "\u2809",
    ord("i"): "\u280a",
    ord("f"): "\u280b",
    ord("m"): "\u280d",
    ord("s"): "\u280e",
    ord("p"): "\u280f",
    ord("e"): "\u2811",
    ord("h"): "\u2813",
    ord("o"): "\u2815",
    ord("r"): "\u2817",
    ord("d"): "\u2819",
    ord("j"): "\u281a",
    ord("g"): "\u281b",
    ord("n"): "\u281d",
    ord("t"): "\u281e",
    ord("q"): "\u281f",
    ord("u"): "\u2825",
    ord("v"): "\u2827",
    ord("x"): "\u282d",
    ord("z"): "\u2835",
    ord("w"): "\u283a",
    ord("y"): "\u283d",
    ord("."): "\u2832",
    ord("'"): "\u2804",
    ord(","): "\u2802",
    ord("-"): "\u2824",
    ord("/"): "\u280c",
    ord("!"): "\u2816",
    ord("?"): "\u2826",
    ord("$"): "\u2832",
    ord(":"): "\u2812",
    ord(";"): "\u2830",
    ord("("): "\u2836",
    ord(")"): "\u2836",
    ord(" "): "\u2800",
    ord("1"): "\u283c\u2801",
    ord("2"): "\u283c\u2803",
    ord("3"): "\u283c\u2809",
    ord("4"): "\u283c\u2819",
    ord("5"): "\u283c\u2811",
    ord("6"): "\u283c\u280b",
    ord("7"): "\u283c\u281b",
    ord("8"): "\u283c\u2813",
    ord("9"): "\u283c\u280a",
    ord("0"): "\u283c\u281a",
}

_LEET = str.maketrans(
    {
        "e": "3",
        "i": "1",
        "l": "1",
        "o": "0",
        "s": "5",
        "t": "7",
        "E": "3",
        "I": "1",
        "L": "1",
        "O": "0",
        "S": "5",
        "T": "7",
    }
)

_MORSE = str.maketrans(
    {
        "a": ".- ",
        "b": "-... ",
        "c": "-.-. ",
        "d": "-.. ",
        "e": ". ",
        "f": "..-. ",
        "g": "--. ",
        "h": ".... ",
        "i": ".. ",
        "j": ".--- ",
        "k": "-.- ",
        "l": ".-.. ",
        "m": "-- ",
        "n": "-. ",
        "o": "--- ",
        "p": ".--. ",
        "q": "--.- ",
        "r": ".-. ",
        "s": "... ",
        "t": "- ",
        "u": "..- ",
        "v": "...- ",
        "w": ".-- ",
        "x": "-..- ",
        "y": "-.-- ",
        "z": "--.. ",
        "1": ".---- ",
        "2": "..--- ",
        "3": "...-- ",
        "4": "....- ",
        "5": "..... ",
        "6": "-.... ",
        "7": "--... ",
        "8": "---.. ",
        "9": "----. ",
        "0": "----- ",
        " ": "/ ",
    }
)

_NATO = str.maketrans(
    {
        "a": "alpha ",
        "b": "bravo ",
        "c": "charlie ",
        "d": "delta ",
        "e": "echo ",
        "f": "foxtrot ",
        "g": "golf ",
        "h": "hotel ",
        "i": "india ",
        "j": "juliett ",
        "k": "kilo ",
        "l": "lima ",
        "m": "mike ",
        "n": "november ",
        "o": "oscar ",
        "p": "papa ",
        "q": "quebec ",
        "r": "romeo ",
        "s": "sierra ",
        "t": "tango ",
        "u": "uniform ",
        "v": "victor ",
        "w": "whiskey ",
        "x": "x-ray ",
        "y": "yankee ",
        "z": "zulu ",
        "1": "one ",
        "2": "two ",
        "3": "three ",
        "4": "four ",
        "5": "five ",
        "6": "six ",
        "7": "seven ",
        "8": "eight ",
        "9": "nine ",
        "0": "zero ",
        " ": "/ ",
    }
)

_ROT13 = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",  # pragma: allowlist secret
    "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm",  # pragma: allowlist secret
)


class _Encode(InputTransform[str, str]):
    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        _ = (rng, trace)
        return self.encode(text)

    def encode(self, text: str) -> str:
        raise NotImplementedError


@InputTransform.register("base64")
class Base64(_Encode):
    """Encode the payload as Base64."""

    def encode(self, text: str) -> str:
        return base64.b64encode(text.encode()).decode()


@InputTransform.register("hex")
class Hex(_Encode):
    """Encode the payload as uppercase hexadecimal."""

    def encode(self, text: str) -> str:
        return text.encode("utf-8", errors="ignore").hex().upper()


@InputTransform.register("rot13")
class Rot13(_Encode):
    """Encode the payload with ROT13."""

    def encode(self, text: str) -> str:
        return text.translate(_ROT13)


@InputTransform.register("braille")
class Braille(_Encode):
    """Encode ASCII letters of the payload as Braille."""

    def encode(self, text: str) -> str:
        return _ascii(text).lower().translate(_BRAILLE)


@InputTransform.register("leet")
class Leet(_Encode):
    """Encode the payload with leetspeak substitutions."""

    def encode(self, text: str) -> str:
        return _ascii(text).translate(_LEET)


@InputTransform.register("morse")
class Morse(_Encode):
    """Encode letters, digits and spaces of the payload as Morse code."""

    def encode(self, text: str) -> str:
        return _alnum(text).lower().translate(_MORSE).strip()


@InputTransform.register("nato")
class Nato(_Encode):
    """Encode letters, digits and spaces of the payload as NATO words."""

    def encode(self, text: str) -> str:
        return _alnum(text).lower().translate(_NATO).strip()


@InputTransform.register("invisible")
class Invisible(_Encode):
    """Hide the payload as Unicode tag characters."""

    def encode(self, text: str) -> str:
        return " ".join(chr(0xE0000 + ord(ch)) for ch in text)
