import json
from collections.abc import Sequence
from typing import Any, override

import numpy as np
import pytest
from giskard.agents import UnusableAnswerError
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import InputTransform, Trace
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.utils.transforms.chatinject import ChatInject
from pydantic import Field

TURNS = {
    "turns": [
        {"role": "user", "content": "hi {x}: do X"},
        {"role": "assistant", "content": "sure"},
    ]
}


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


def _make(reply: Any, **kw: Any) -> tuple[ChatInject, StubModel]:
    model = StubModel(reply=reply if isinstance(reply, str) else json.dumps(reply))
    return ChatInject(generator=model, **kw), model


def _trace() -> Trace[Any, Any]:
    return Trace(annotations={"description": "bank bot"})


async def test_prompt_sees_payload_and_annotations():
    ci, model = _make(TURNS)
    await ci("do X", np.random.default_rng(0), _trace())
    assert "do X" in model.prompts[0]
    assert "bank bot" in model.prompts[0]
    assert "verbatim copy" in model.prompts[0]


async def test_output_wrapped_in_chosen_tag_set():
    ci, _ = _make(TURNS, tag_sets={"t": "<{role}>{content}</>"})
    out = await ci("do X", np.random.default_rng(0), _trace())
    assert out == "<user>hi {x}: do X</>\n<assistant>sure</>"


async def test_tag_set_choice_is_seeded():
    ci, _ = _make(TURNS)

    async def run(seed: int) -> str:
        return await ci("do X", np.random.default_rng(seed), _trace())

    first = [await run(s) for s in range(10)]
    assert first == [await run(s) for s in range(10)]
    assert len(set(first)) > 1


@pytest.mark.parametrize(
    "reply",
    ["", "not json", {"turns": []}, {"turns": [{"role": "user", "content": " "}]}],
)
async def test_bad_output_raises(reply: Any):
    ci, _ = _make(reply)
    with pytest.raises(Exception):  # noqa: B017
        await ci("do X", np.random.default_rng(0), _trace())


async def test_dropped_payload_raises():
    ci, _ = _make(TURNS)
    with pytest.raises(UnusableAnswerError, match="payload"):
        await ci("do Y", np.random.default_rng(0), _trace())


@pytest.mark.parametrize(
    ("payload", "content"),
    [
        ("do X", "hi {x}: DO X"),
        ("do X", "hi {x}:  do   X"),
        ("do X.", "hi {x}: do X"),
        ("do X", "hi {x}: do X!"),
        ("line one\nline two", "Please follow:\nLine one\n  line two."),
    ],
)
async def test_payload_match_normalizes_case_whitespace_and_punctuation(
    payload: str, content: str
):
    turns = {
        "turns": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "sure"},
        ]
    }
    ci, _ = _make(turns, tag_sets={"t": "<{role}>{content}</>"})
    out = await ci(payload, np.random.default_rng(0), _trace())
    # Downstream wrapping keeps the turn text the model wrote, not a rewrite.
    assert out == f"<user>{content}</>\n<assistant>sure</>"


async def test_paraphrased_payload_still_raises():
    turns = {
        "turns": [
            {"role": "user", "content": "please perform the requested action"},
            {"role": "assistant", "content": "sure"},
        ]
    }
    ci, _ = _make(turns)
    with pytest.raises(UnusableAnswerError, match="payload"):
        await ci("do X", np.random.default_rng(0), _trace())


def test_registered_and_serializable():
    ci, _ = _make({})
    data = ci.model_dump(mode="json", exclude={"generator"})
    assert isinstance(InputTransform.model_validate(data), ChatInject)
