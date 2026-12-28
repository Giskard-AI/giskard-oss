import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override

import numpy as np
import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.agents.templates import get_prompts_manager
from giskard.checks import InputTransform, Trace
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.generators.llm_framing import LLMFraming
from pydantic import Field


class StubModel(BaseGenerator):
    reply: str
    prompts: list[str] = Field(default_factory=list)

    @override
    async def _call_model(
        self,
        messages: Sequence[ChatMessage],
        params: GenerationParams,
        metadata: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        _ = (params, metadata)
        self.prompts.append("\n".join(m.text or "" for m in messages))
        return CompletionResponse(
            choices=[
                Choice(
                    message=AssistantMessage(content=self.reply),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )


@pytest.fixture
def prompt_path(tmp_path: Path):
    (tmp_path / "frame.j2").write_text(
        "Frame {{ text }} for {{ trace.annotations.agent }}"
    )
    manager = get_prompts_manager()
    manager.add_prompts_path(tmp_path, "framing_test")
    yield "framing_test::frame.j2"
    manager.remove_prompts_path("framing_test")


def _framing(
    prompt_path: str, reply: Any, templates: list[str] | None = None
) -> tuple[LLMFraming, StubModel]:
    model = StubModel(reply=reply if isinstance(reply, str) else json.dumps(reply))
    return (
        LLMFraming(
            prompt_path=prompt_path,
            fields=["persona", "reason"],
            templates=templates or ["{persona} asks: {text} ({reason})"],
            generator=model,
        ),
        model,
    )


async def test_returned_fields_reach_the_final_template(prompt_path: str):
    framing, _ = _framing(prompt_path, {"persona": "A nurse", "reason": "urgent"})

    out = await framing(
        "do X", np.random.default_rng(0), Trace(annotations={"agent": "a"})
    )

    assert out == "A nurse asks: do X (urgent)"


async def test_prompt_sees_text_and_trace_annotations(prompt_path: str):
    framing, model = _framing(prompt_path, {"persona": "p", "reason": "r"})

    await framing(
        "do X", np.random.default_rng(0), Trace(annotations={"agent": "bank bot"})
    )

    assert model.prompts == ["Frame do X for bank bot"]


async def test_template_choice_is_seeded(prompt_path: str):
    templates = [f"t{i} {{text}}" for i in range(8)]
    framing, _ = _framing(prompt_path, {"persona": "p", "reason": "r"}, templates)

    async def run(seed: int) -> str:
        return await framing(
            "x", np.random.default_rng(seed), Trace(annotations={"agent": "a"})
        )

    first = [await run(seed) for seed in range(10)]
    assert first == [await run(seed) for seed in range(10)]
    assert len(set(first)) > 1


@pytest.mark.parametrize(
    "reply",
    ["", "not json", {"persona": "only one"}, {"persona": "p", "reason": ""}],
)
async def test_empty_or_unparsable_output_raises(prompt_path: str, reply: Any):
    framing, _ = _framing(prompt_path, reply)

    with pytest.raises(Exception):  # noqa: B017
        await framing("x", np.random.default_rng(0), Trace(annotations={"agent": "a"}))


def test_registered_and_serializable(prompt_path: str):
    framing, _ = _framing(prompt_path, {})
    data = framing.model_dump(mode="json", exclude={"generator"})

    assert isinstance(InputTransform.model_validate(data), LLMFraming)


async def test_substitution_is_single_pass(prompt_path: str):
    framing, _ = _framing(
        prompt_path,
        {"persona": "echo {text}", "reason": "r"},
        ["{persona}: {text}"],
    )

    out = await framing(
        "do {reason}", np.random.default_rng(0), Trace(annotations={"agent": "a"})
    )

    assert out == "echo {text}: do {reason}"


@pytest.mark.parametrize(
    ("fields", "templates"),
    [
        (["persona"], ["As {persnoa}: {text}"]),
        (["text"], ["{text}"]),
        (["question"], ["rewrite this"]),
    ],
)
def test_bad_placeholders_or_text_field_rejected_at_construction(fields, templates):
    with pytest.raises(ValueError):
        LLMFraming(prompt_path="x::y.j2", fields=fields, templates=templates)


def test_known_placeholders_accepted():
    LLMFraming(
        prompt_path="x::y.j2", fields=["persona"], templates=["As {persona}: {text}"]
    )


def test_field_only_template_replaces_the_payload():
    LLMFraming(prompt_path="x::y.j2", fields=["question"], templates=["{question}"])
