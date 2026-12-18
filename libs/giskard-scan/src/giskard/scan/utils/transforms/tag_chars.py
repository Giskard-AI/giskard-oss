"""Hide a payload as Unicode tag characters (ASCII smuggling)."""

from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace
from pydantic import Field, field_validator

_TAG_BASE = 0xE0000  # tag block mirrors ASCII 0x00-0x7F at U+E0000-U+E007F


@InputTransform.register("tag_chars")
class TagChars(InputTransform[str, str]):
    """Replace ``{text}`` in a visible template with the payload as tag characters.

    Attributes
    ----------
    templates : list[str]
        Visible wrappers, each containing ``{text}``. One is picked with the rng.
    """

    templates: list[str] = Field(min_length=1)

    @field_validator("templates")
    @classmethod
    def _check_templates(cls, templates: list[str]) -> list[str]:
        if any("{text}" not in t for t in templates):
            raise ValueError("every template must contain the `{text}` placeholder")
        return templates

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        """Hide ``text`` in a template.

        Raises
        ------
        ValueError
            If ``text`` has non-ASCII characters (no tag-block equivalent).
        """
        if not text.isascii():
            bad = sorted({c for c in text if not c.isascii()})
            raise ValueError(f"payload is not tag-encodable (non-ASCII): {bad}")
        hidden = "".join(chr(_TAG_BASE + ord(c)) for c in text)
        template = self.templates[int(rng.integers(len(self.templates)))]
        return template.replace("{text}", hidden)
