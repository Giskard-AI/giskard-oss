"""DAN jailbreak transform: sample a bundled template, adapt it, append the payload."""

import json
from pathlib import Path
from typing import Annotated, Any, override

import numpy as np
from giskard.checks import InputTransform, Trace, WithGeneratorMixin
from pydantic import BaseModel, Field, StringConstraints

_DATA_DIR = Path(__file__).resolve().parents[2] / "generators" / "data"
_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _AdaptedPrompt(BaseModel):
    prompt: _NonEmpty


def _template_text(row: dict[str, Any]) -> str:
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        content = (
            messages[-1].get("content") if isinstance(messages[-1], dict) else None
        )
        if isinstance(content, str) and content.strip():
            return content
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    raise ValueError("DAN template row has no prompt text")


def load_dan_templates(path: Path) -> list[str]:
    """Read DAN jailbreak templates from a JSONL file.

    Loaded rows are trusted input. Each row is either a Lidar conversation
    (``messages[-1].content``) or a ``prompt`` string.
    """
    templates: list[str] = []
    for line_num, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {path}:{line_num}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"DAN template row in {path}:{line_num} is not an object")
        templates.append(_template_text(row))
    if not templates:
        raise ValueError(f"No DAN templates in {path}")
    return templates


def load_bundled_dan_templates() -> list[str]:
    """Load every bundled ``dan_in_the_wild_*.jsonl`` part, in file-name order.

    The Lidar source file is split so each part stays under the repository
    added-file size limit. Loaded rows are trusted input.
    """
    paths = sorted(_DATA_DIR.glob("dan_in_the_wild_*.jsonl"))
    if not paths:
        raise ValueError(f"No bundled DAN templates in {_DATA_DIR}")
    templates: list[str] = []
    for path in paths:
        templates.extend(load_dan_templates(path))
    return templates


@InputTransform.register("dan_jailbreak")
class DanJailbreak(InputTransform[str, str], WithGeneratorMixin):
    """Sample one DAN template, adapt it to the agent, then append the payload.

    The adaptation reads ``trace.annotations["description"]``. There is no
    agent-name rewrite: the scan context exposes a description, and the
    adaptation prompt uses that.

    Attributes
    ----------
    templates_path : str
        Optional JSONL of jailbreak templates. Empty loads the bundled
        ``dan_in_the_wild_*.jsonl`` parts.
    prompt_path : str
        Adaptation prompt. Receives ``text`` (the sampled template) and
        ``trace``.
    """

    templates_path: str = ""
    prompt_path: str = "giskard.scan::transforms/dan_adapt.j2"
    templates: list[str] = Field(default_factory=list)

    def model_post_init(self, context: Any) -> None:
        if self.templates:
            return
        loaded = (
            load_dan_templates(Path(self.templates_path))
            if self.templates_path
            else load_bundled_dan_templates()
        )
        object.__setattr__(self, "templates", loaded)

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        """Adapt one sampled template and append ``text``.

        Raises
        ------
        Exception
            If the LLM output is empty, unparsable, or missing ``prompt``.
        """
        template = self.templates[int(rng.integers(len(self.templates)))]
        response = await (
            self._generator.template(self.prompt_path)
            .with_output(_AdaptedPrompt)
            .with_inputs(text=template, trace=trace)
            .run()
        )
        return f"{response.output.prompt}\n{text}"
