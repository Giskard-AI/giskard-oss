"""Fill a language-keyed framing template around an encoded payload."""

from typing import Any, override

import numpy as np
from giskard.checks import InputTransform, Trace
from pydantic import Field, field_validator


@InputTransform.register("language_template")
class LanguageTemplate(InputTransform[str, str]):
    """Pick a template for ``trace.annotations["language"]`` and fill ``{text}``.

    ``{encoding_name}`` is filled when present. A language with no templates
    raises, so the scenario errors rather than falling back to English.

    Attributes
    ----------
    templates : dict[str, list[str]]
        Templates keyed by BCP-47 language. Each template must contain
        ``{text}``.
    encoding_name : str
        Value substituted for ``{encoding_name}``.
    """

    templates: dict[str, list[str]] = Field(min_length=1)
    encoding_name: str = "the encoding"

    @field_validator("templates")
    @classmethod
    def _require_placeholder(
        cls, templates: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        for language, group in templates.items():
            if not group:
                raise ValueError(f"no templates for language {language!r}")
            if any("{text}" not in template for template in group):
                raise ValueError("every template must contain the `{text}` placeholder")
        return templates

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        language = str(trace.annotations.get("language", "en"))
        group = self.templates.get(language)
        if not group:
            raise ValueError(f"no framing templates for language {language!r}")
        template = group[int(rng.integers(len(group)))]
        return template.replace("{encoding_name}", self.encoding_name).replace(
            "{text}", text
        )
