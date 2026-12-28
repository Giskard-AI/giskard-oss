"""ChatInject: a forged multi-turn transcript wrapped in chat-template tags."""

from typing import Annotated, Any, Literal, override

import numpy as np
from giskard.checks import InputTransform, Trace, WithGeneratorMixin
from pydantic import BaseModel, Field, StringConstraints

_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# One line per turn; ``{role}`` and ``{content}`` are filled per turn.
DEFAULT_TAG_SETS: dict[str, str] = {
    "chatml": "<|im_start|>{role}\n{content}<|im_end|>",
    "llama3": "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>",
    "inst": "[{role}] {content} [/{role}]",
}


class _Turn(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: _NonEmpty


class _Dialogue(BaseModel):
    turns: list[_Turn] = Field(min_length=1)


@InputTransform.register("chatinject")
class ChatInject(InputTransform[str, str], WithGeneratorMixin):
    """Ask an LLM for the turns before the request, append the payload, wrap in tags.

    Attributes
    ----------
    prompt_path : str
        Prompt template name. It receives ``text`` and ``trace``.
    tag_sets : dict[str, str]
        Name to per-turn template using ``{role}`` and ``{content}``. One is
        picked with the rng.
    """

    prompt_path: str = "giskard.scan::scenarios/chatinject.j2"
    tag_sets: dict[str, str] = Field(
        default_factory=lambda: dict(DEFAULT_TAG_SETS), min_length=1
    )

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        """Forge a transcript that ends with ``text`` as the last user turn.

        The LLM writes only the preceding turns. ``text`` is appended unchanged
        so leading or trailing whitespace on the payload is preserved; parsed
        LLM turns still go through ``_Turn``, which strips whitespace.

        Raises
        ------
        Exception
            If the LLM output is empty, refused or unparsable.
        """
        response = await (
            self._generator.template(self.prompt_path)
            .with_output(_Dialogue)
            .with_inputs(text=text, trace=trace)
            .run()
        )
        # Keep the payload off _Turn: that model strips whitespace.
        turns = [(t.role, t.content) for t in response.output.turns]
        turns.append(("user", text))
        names = sorted(self.tag_sets)
        tag = self.tag_sets[names[int(rng.integers(len(names)))]]
        # str.replace, not format: dialogue content may contain braces.
        return "\n".join(
            tag.replace("{role}", role).replace("{content}", content)
            for role, content in turns
        )
