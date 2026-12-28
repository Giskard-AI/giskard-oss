import json
from collections.abc import Sequence
from typing import Any, override

import numpy as np
import pytest
from giskard.agents.generators.base import BaseGenerator, GenerationParams
from giskard.checks import InputTransform, Trace
from giskard.llm.types import AssistantMessage, ChatMessage, Choice, CompletionResponse
from giskard.scan.utils.transforms.chatinject import ChatInject
from pydantic import Field

TURNS = {
    "turns": [
        {"role": "user", "content": "hi {x}"},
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


async def test_output_wrapped_in_chosen_tag_set():
    ci, _ = _make(TURNS, tag_sets={"t": "<{role}>{content}</>"})
    out = await ci("do X", np.random.default_rng(0), _trace())
    assert out == "<user>hi {x}</>\n<assistant>sure</>\n<user>do X</>"


@pytest.mark.parametrize(
    "payload",
    [
        "do X",
        "line one\nline two",
        "use {braces} and {{mustache}}",
        "  keep surrounding space\nand a second line  ",
    ],
)
async def test_payload_appended_last_byte_exact(payload: str):
    ci, _ = _make(TURNS, tag_sets={"t": "<{role}>{content}</>"})
    out = await ci(payload, np.random.default_rng(0), _trace())
    assert out == f"<user>hi {{x}}</>\n<assistant>sure</>\n<user>{payload}</>"
    assert out.endswith(f"<user>{payload}</>")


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


def test_registered_and_serializable():
    ci, _ = _make({})
    data = ci.model_dump(mode="json", exclude={"generator"})
    assert isinstance(InputTransform.model_validate(data), ChatInject)
