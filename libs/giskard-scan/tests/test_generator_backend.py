import pytest
from giskard.checks import Equals, Scenario, Suite, set_default_generator
from giskard.checks.settings import GeneratorBackend
from giskard.scan.utils.recommendation import generate_quality_recommendation

pytest.importorskip("any_llm")


@pytest.mark.parametrize("backend", ["legacy", "any-llm"])
async def test_recommendation_with_each_backend(
    backend: GeneratorBackend, monkeypatch: pytest.MonkeyPatch
):
    from any_llm.types.completion import (  # pyright: ignore[reportMissingImports]
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
    )
    from giskard.agents import Generator, LLMGenerator
    from giskard.llm.types import AssistantMessage, CompletionResponse
    from giskard.llm.types import Choice as LegacyChoice

    async def legacy(self, messages, params, metadata=None):
        return CompletionResponse(
            choices=[
                LegacyChoice(
                    message=AssistantMessage(content="- fix it"),
                    finish_reason="stop",
                    index=0,
                )
            ]
        )

    async def new(self, messages, params=None, metadata=None):
        return ChatCompletion(
            id="x",
            created=0,
            model="m",
            object="chat.completion",
            choices=[
                Choice(
                    index=0,
                    finish_reason="stop",
                    message=ChatCompletionMessage(role="assistant", content="- fix it"),
                )
            ],
        )

    monkeypatch.setattr(Generator, "_call_model", legacy)
    monkeypatch.setattr(LLMGenerator, "complete", new)
    monkeypatch.setattr(
        "giskard.checks.settings._default_generator", None
    )  # restored on teardown
    set_default_generator("openai/gpt-4o-mini", backend=backend)

    failing = (
        Scenario("fails")
        .interact("a")
        .check(Equals(expected_value="b", target_key="trace.last.outputs"))
        .with_tags(["quality:accuracy", "component:llm"])
    )

    async def target(inputs: str) -> str:
        return inputs

    result = await Suite(name="s").append(failing).run(target=target)
    assert await generate_quality_recommendation(result) == "- fix it"
