import pytest
from giskard.agents import Generator
from giskard.checks import get_default_generator, set_default_generator
from giskard.checks.settings import GeneratorBackend

any_llm = pytest.importorskip("any_llm")
from giskard.agents import LLMGenerator  # noqa: E402


def test_default_is_legacy():
    assert type(get_default_generator()) is Generator


def test_backend_option_selects_any_llm():
    set_default_generator("openai/gpt-4o-mini", backend="any-llm")
    assert isinstance(get_default_generator(), LLMGenerator)


def test_env_var_selects_any_llm(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GISKARD_GENERATOR_BACKEND", "any-llm")
    assert isinstance(get_default_generator(), LLMGenerator)
    set_default_generator("openai/gpt-4o-mini")
    assert isinstance(get_default_generator(), LLMGenerator)


def test_option_overrides_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GISKARD_GENERATOR_BACKEND", "any-llm")
    set_default_generator("openai/gpt-4o-mini", backend="legacy")
    assert type(get_default_generator()) is Generator


def test_backend_with_instance_rejected():
    with pytest.raises(ValueError):
        set_default_generator(Generator(model="openai/gpt-4o-mini"), backend="legacy")


def _patch_backends(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Make both generator classes answer ``text`` without any network call."""
    from any_llm.types.completion import (  # pyright: ignore[reportMissingImports]
        ChatCompletion,
        ChatCompletionMessage,
        Choice,
    )
    from giskard.llm.types import AssistantMessage, CompletionResponse
    from giskard.llm.types import Choice as LegacyChoice

    async def legacy(self, messages, params, metadata=None):
        return CompletionResponse(
            choices=[
                LegacyChoice(
                    message=AssistantMessage(content=text),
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
                    message=ChatCompletionMessage(role="assistant", content=text),
                )
            ],
        )

    monkeypatch.setattr(Generator, "_call_model", legacy)
    monkeypatch.setattr(LLMGenerator, "complete", new)


@pytest.mark.parametrize("backend", ["legacy", "any-llm"])
async def test_check_runs_with_each_backend(
    backend: GeneratorBackend, monkeypatch: pytest.MonkeyPatch
):
    from giskard.checks import CheckStatus, Conformity, Trace

    _patch_backends(monkeypatch, '{"passed": true, "reason": "ok"}')
    set_default_generator("openai/gpt-4o-mini", backend=backend)
    result = await Conformity(rule="Be polite.").run(Trace())
    assert result.status == CheckStatus.PASS
