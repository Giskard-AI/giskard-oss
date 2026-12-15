import importlib.util
import sys
from typing import Any, cast

import pytest
from giskard.agents import Generator
from giskard.checks import get_default_generator, set_default_generator
from giskard.checks.settings import GeneratorBackend

# Only the tests that build or stub an any-llm generator need the extra.
requires_any_llm = pytest.mark.skipif(
    importlib.util.find_spec("any_llm") is None, reason="any-llm extra not installed"
)


def test_default_is_legacy():
    assert type(get_default_generator()) is Generator


def test_backend_with_instance_rejected():
    with pytest.raises(ValueError):
        set_default_generator(Generator(model="openai/gpt-4o-mini"), backend="legacy")


def test_option_overrides_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", "any-llm")
    set_default_generator("openai/gpt-4o-mini", backend="legacy")
    assert type(get_default_generator()) is Generator


def test_any_llm_without_extra_raises_install_hint(monkeypatch: pytest.MonkeyPatch):
    import giskard.agents

    # Simulate a missing extra: the lazy LLMGenerator export imports ._v2.
    monkeypatch.delitem(vars(giskard.agents), "LLMGenerator", raising=False)
    monkeypatch.setitem(sys.modules, "giskard.agents._v2", None)
    with pytest.raises(ImportError, match=r"giskard-agents\[any-llm\]"):
        set_default_generator("openai/gpt-4o-mini", backend="any-llm")


@requires_any_llm
def test_backend_option_selects_any_llm():
    from giskard.agents import LLMGenerator

    set_default_generator("openai/gpt-4o-mini", backend="any-llm")
    assert isinstance(get_default_generator(), LLMGenerator)


@requires_any_llm
def test_env_var_selects_any_llm(monkeypatch: pytest.MonkeyPatch):
    from giskard.agents import LLMGenerator

    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", "any-llm")
    assert isinstance(get_default_generator(), LLMGenerator)
    set_default_generator("openai/gpt-4o-mini")
    assert isinstance(get_default_generator(), LLMGenerator)


def test_settings_generator_reused_until_config_changes(
    monkeypatch: pytest.MonkeyPatch,
):
    first = get_default_generator()
    assert get_default_generator() is first
    monkeypatch.setenv("GISKARD_CHECKS_DEFAULT_MODEL", "openai/gpt-4o")
    assert get_default_generator() is not first


def _patch_backends(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Make both generator classes answer ``text`` without any network call."""
    from any_llm.types.completion import ChatCompletion, ChatCompletionMessage, Choice
    from giskard.agents import LLMGenerator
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


@requires_any_llm
@pytest.mark.parametrize("backend", ["legacy", "any-llm"])
async def test_check_runs_with_each_backend(
    backend: GeneratorBackend, monkeypatch: pytest.MonkeyPatch
):
    from giskard.checks import CheckStatus, Conformity, Trace

    _patch_backends(monkeypatch, '{"passed": true, "reason": "ok"}')
    set_default_generator("openai/gpt-4o-mini", backend=backend)
    result = await Conformity(rule="Be polite.").run(Trace())
    assert result.status == CheckStatus.PASS


@requires_any_llm
def test_string_judge_uses_selected_backend(monkeypatch: pytest.MonkeyPatch):
    from giskard.agents import LLMGenerator
    from giskard.checks import BaseJudge, LLMChatJudge

    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", "any-llm")
    judge = BaseJudge.parse("openai/gpt-4o")
    assert isinstance(judge, LLMChatJudge)
    assert isinstance(judge.generator, LLMGenerator)


@pytest.mark.parametrize("bad", ["foo", "any_llm", "", None])
def test_invalid_backend_option_rejected(bad: object):
    with pytest.raises(ValueError, match="backend"):
        set_default_generator("openai/gpt-4o-mini", backend=cast(Any, bad))


@pytest.mark.parametrize("bad", ["foo", "any_llm", ""])
def test_invalid_env_backend_rejected(monkeypatch: pytest.MonkeyPatch, bad: str):
    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", bad)
    with pytest.raises(ValueError, match="(?i)generator_backend"):
        get_default_generator()


@requires_any_llm
def test_string_judge_honours_explicit_backend():
    from giskard.agents import LLMGenerator
    from giskard.checks import BaseJudge, LLMChatJudge

    set_default_generator("openai/gpt-4o-mini", backend="any-llm")
    judge = BaseJudge.parse("openai/gpt-4o")
    assert isinstance(judge, LLMChatJudge)
    assert isinstance(judge.generator, LLMGenerator)


@requires_any_llm
def test_string_judge_follows_default_generator_instance():
    from giskard.agents import LLMGenerator
    from giskard.checks import BaseJudge, LLMChatJudge

    set_default_generator(cast(Any, LLMGenerator(model="openai/gpt-4o-mini")))
    judge = BaseJudge.parse("openai/gpt-4o")
    assert isinstance(judge, LLMChatJudge)
    assert isinstance(judge.generator, LLMGenerator)


@requires_any_llm
def test_any_llm_generator_dump_loads_as_judge():
    from giskard.agents import LLMGenerator
    from giskard.checks import BaseJudge, LLMChatJudge

    dumped = LLMGenerator(model="openai/gpt-4o-mini").model_dump(mode="json")
    loaded = BaseJudge.parse(dumped)
    assert isinstance(loaded, LLMChatJudge)
    assert isinstance(loaded.generator, LLMGenerator)
    assert loaded.generator.model == "openai/gpt-4o-mini"


@requires_any_llm
def test_string_judge_follows_legacy_default_instance_over_env(
    monkeypatch: pytest.MonkeyPatch,
):
    from giskard.checks import BaseJudge, LLMChatJudge

    monkeypatch.setenv("GISKARD_CHECKS_GENERATOR_BACKEND", "any-llm")
    set_default_generator(Generator(model="openai/gpt-4o-mini"))
    judge = BaseJudge.parse("openai/gpt-4o")
    assert isinstance(judge, LLMChatJudge)
    assert type(judge.generator) is Generator
