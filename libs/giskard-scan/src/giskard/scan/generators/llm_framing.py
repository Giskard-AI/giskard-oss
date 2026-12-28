"""LLM-written framing around a payload."""

import re
from typing import Annotated, Any, Self, override

import numpy as np
from giskard.checks import InputTransform, Trace, WithGeneratorMixin
from pydantic import BaseModel, Field, StringConstraints, create_model, model_validator

_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@InputTransform.register("llm_framing")
class LLMFraming(InputTransform[str, str], WithGeneratorMixin):
    """Ask an LLM for framing fields, then fill one final template with them.

    Attributes
    ----------
    prompt_path : str
        Prompt template name. It receives ``text`` and ``trace``
        (read ``trace.annotations``).
    fields : list[str]
        Keys the LLM must return as non-empty JSON strings.
    templates : list[str]
        Final messages filled with ``{text}`` and the returned fields. One is
        picked with the rng. A template may omit ``{text}`` when a returned
        field replaces the payload.
    """

    prompt_path: str
    fields: list[str] = Field(min_length=1)
    templates: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_placeholders(self) -> Self:
        if "text" in self.fields:
            raise ValueError("`text` is reserved for the payload, not a field name")
        allowed = {"text", *self.fields}
        field_names = set(self.fields)
        for template in self.templates:
            names = set(re.findall(r"\{(\w+)\}", template))
            if unknown := names - allowed:
                raise ValueError(
                    f"template uses unknown placeholders: {sorted(unknown)}"
                )
            if "text" not in names and not names & field_names:
                raise ValueError(
                    "every template must contain `{text}` or a generated field"
                )
        return self

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        """Frame ``text``.

        Raises
        ------
        Exception
            If the LLM output is empty, unparsable or misses a field.
        """
        model_fields: dict[str, Any] = {name: (_NonEmpty, ...) for name in self.fields}
        output_model: type[BaseModel] = create_model("LLMFramingOutput", **model_fields)
        response = await (
            self._generator.template(self.prompt_path)
            .with_output(output_model)
            .with_inputs(text=text, trace=trace)
            .run()
        )
        template = self.templates[int(rng.integers(len(self.templates)))]
        # Single pass: values containing ``{text}`` etc. are not re-substituted.
        values = {**response.output.model_dump(), "text": text}
        return re.sub(
            r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), template
        )
