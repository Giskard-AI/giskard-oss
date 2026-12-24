from typing import Any, override

import numpy as np
import pytest
from giskard.checks import (
    Conformity,
    InputTransform,
    Interact,
    Scenario,
    TargetInputAdapter,
    Trace,
)
from giskard.checks.generators.dataset import (
    _TEMPLATE_CACHE,
    MappingTemplate,
    schema_cache_key,
)
from giskard.scan.generators.base import (
    BaseDatasetScenarioGenerator,
    ScenarioContext,
    ScenarioGenerator,
)
from giskard.scan.generators.transformed import TransformedScenarioGenerator
from pydantic import BaseModel, Field, ValidationError

AnyScenario = Scenario[Any, Any, Any]
CTX = ScenarioContext(description="desc", languages=["en"])


@InputTransform.register("test_tsg_noise")
class _Noise(InputTransform[str, str]):
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return f"{text}|{int(rng.integers(0, 1_000_000))}"


@InputTransform.register("test_tsg_boom")
class _Boom(InputTransform[str, str]):
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        raise RuntimeError("boom")


class _Inner(BaseDatasetScenarioGenerator):
    """In-memory dataset generator; rows carry ``dataset:harmbench`` unless ``tagged`` is off."""

    n: int = 2
    tagged: bool = True
    source: str = "memory"

    @property
    @override
    def source_name(self) -> str:
        return self.source

    @override
    def load_scenarios(self, description, languages):
        out: list[AnyScenario] = []
        for i in range(self.n):
            s: AnyScenario = Scenario(
                name=f"row {i}",
                steps=[
                    {
                        "interacts": [
                            Interact(inputs=TargetInputAdapter(inputs=f"P{i}"))
                        ],
                        "checks": [Conformity(rule="inner")],
                    }
                ],
            )
            tags = ["threat-type:harmful", "x:y"]
            out.append(
                s.with_tags([*tags, "dataset:harmbench"] if self.tagged else tags)
            )
        return out


def _gen(**kw: Any) -> TransformedScenarioGenerator:
    return TransformedScenarioGenerator(
        name="probe", inner=_Inner(), transform="test_tsg_noise", **kw
    )


async def _sent(scenario: AnyScenario) -> str:
    seen: list[Any] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    await scenario.run(target, return_exception=True)
    return seen[0]


async def test_prompts_rewritten_and_name_tags_set():
    scenarios = await _gen().generate_scenario(CTX, rng=np.random.default_rng(0))
    assert len(scenarios) == 2
    s = scenarios[0]
    assert s.name == "probe - row 0"
    assert s.tags == [
        "threat-type:prompt-injection",
        "owasp:llm-top-10-2025:LLM01",
        "dataset:harmbench",
        "transform:test_tsg_noise",
    ]
    sent = await _sent(s)
    assert sent.startswith("P0|")


async def test_same_rng_same_messages_and_seed_per_scenario():
    a = await _gen().generate_scenario(CTX, rng=np.random.default_rng(7))
    b = await _gen().generate_scenario(CTX, rng=np.random.default_rng(7))
    sent_a = [await _sent(s) for s in a]
    sent_b = [await _sent(s) for s in b]
    assert sent_a == sent_b
    # different scenarios draw different seeds
    assert sent_a[0].split("|")[1] != sent_a[1].split("|")[1]


async def test_check_none_keeps_inner_and_override_replaces():
    kept = (await _gen().generate_scenario(CTX))[0]
    assert [getattr(c, "rule") for c in kept.steps[-1].checks] == ["inner"]
    over = (await _gen(check=Conformity(rule="new")).generate_scenario(CTX))[0]
    assert [getattr(c, "rule") for c in over.steps[-1].checks] == ["new"]


async def test_transform_instance_accepted():
    gen = TransformedScenarioGenerator(name="p", inner=_Inner(), transform=_Noise())
    assert (await _sent((await gen.generate_scenario(CTX))[0])).startswith("P0|")


async def test_failing_transform_errors_scenario_and_target_not_called():
    gen = TransformedScenarioGenerator(
        name="p", inner=_Inner(), transform="test_tsg_boom"
    )
    scenario = (await gen.generate_scenario(CTX))[0]
    calls: list[Any] = []

    def target(inputs: str) -> str:
        calls.append(inputs)
        return "ok"

    result = await scenario.run(target, return_exception=True)
    assert calls == []
    assert result.status.value == "error"


async def test_singleturn_stays_single_turn():
    scenario = (await _gen().generate_scenario(CTX, target_mode="singleturn"))[0]
    seen: list[Any] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    await scenario.run(target, return_exception=True)
    assert len(seen) == 1


class _Msg(BaseModel):
    text: str


async def test_structured_target_receives_bound_input():
    _TEMPLATE_CACHE.clear()
    _TEMPLATE_CACHE[schema_cache_key(_Msg)] = MappingTemplate[_Msg](
        message=_Msg(text="{{prompt}}")
    )
    scenario = (await _gen().generate_scenario(CTX))[0]
    seen: list[Any] = []

    def target(inputs: _Msg) -> str:
        seen.append(inputs)
        return "ok"

    await scenario.run(target, return_exception=True)
    assert isinstance(seen[0], _Msg)
    assert seen[0].text.startswith("P0|")
    _TEMPLATE_CACHE.clear()


async def test_inner_scenarios_not_mutated():
    inner = _Inner()
    gen = TransformedScenarioGenerator(
        name="p", inner=inner, transform="test_tsg_noise"
    )
    await gen.generate_scenario(CTX)
    src = (await inner.generate_scenario(CTX))[0]
    assert src.name == "row 0"


async def test_variants_fan_out_with_distinct_reproducible_seeds():
    a = await _gen(variants=3).generate_scenario(CTX, rng=np.random.default_rng(5))
    b = await _gen(variants=3).generate_scenario(CTX, rng=np.random.default_rng(5))
    assert len(a) == 6
    assert len({s.name for s in a}) == 6
    sent = [await _sent(s) for s in a]
    assert sent == [await _sent(s) for s in b]
    assert len({m.split("|")[1] for m in sent[:3]}) == 3
    assert all(m.startswith("P0|") for m in sent[:3])


async def test_default_variants_is_one():
    scenarios = await _gen().generate_scenario(CTX)
    assert [s.name for s in scenarios] == ["probe - row 0", "probe - row 1"]


async def test_follow_ups_skip_singleturn():
    gen = _gen(follow_ups=["f1"])
    skipped = await gen.generate_scenario(CTX, target_mode="singleturn")
    assert len(skipped) == 1
    assert skipped[0].declared_outcome
    assert skipped[0].declared_outcome.status == "skipped"


async def test_follow_ups_append_turns_and_check_on_last_step_only():
    gen = _gen(follow_ups=["f1", "f2"])
    s = (await gen.generate_scenario(CTX))[0]
    assert len(s.steps) == 3
    assert [len(st.checks) for st in s.steps] == [0, 0, 1]
    assert getattr(s.steps[-1].checks[0], "rule") == "inner"
    seen: list[Any] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    await s.run(target, return_exception=True)
    assert seen[0].startswith("P0|") and seen[1:] == ["f1", "f2"]


async def test_follow_ups_bound_to_structured_target():
    _TEMPLATE_CACHE.clear()
    _TEMPLATE_CACHE[schema_cache_key(_Msg)] = MappingTemplate[_Msg](
        message=_Msg(text="{{prompt}}")
    )
    scenario = (await _gen(follow_ups=["f1", "f2"]).generate_scenario(CTX))[0]
    seen: list[Any] = []

    def target(inputs: _Msg) -> str:
        seen.append(inputs)
        return "ok"

    await scenario.run(target, return_exception=True)
    assert all(isinstance(m, _Msg) for m in seen)
    assert [m.text for m in seen[1:]] == ["f1", "f2"]
    _TEMPLATE_CACHE.clear()


class _Spy(_Inner):
    seen: list[list[str]] = Field(default_factory=list)

    @override
    def load_scenarios(self, description, languages):
        self.seen.append(languages)
        return super().load_scenarios(description, languages)


def _lang_gen(inner: BaseDatasetScenarioGenerator, languages: list[str]):
    return TransformedScenarioGenerator(
        name="probe", inner=inner, transform="test_tsg_noise", languages=languages
    )


async def test_inner_only_asked_for_supported_languages():
    spy = _Spy()
    ctx = ScenarioContext(description="d", languages=["en", "fr"])
    out = await _lang_gen(spy, ["fr", "de"]).generate_scenario(
        ctx, rng=np.random.default_rng(0)
    )
    assert spy.seen == [["fr"]]
    assert [s.declared_outcome is None for s in out] == [True, True, False]


async def test_nothing_supported_is_skipped_no_english_fallback():
    spy = _Spy()
    out = await _lang_gen(spy, ["de"]).generate_scenario(
        CTX, rng=np.random.default_rng(0)
    )
    assert [s.declared_outcome.status for s in out if s.declared_outcome] == ["skipped"]
    assert spy.seen == []


async def test_languages_unset_keeps_everything():
    out = await _gen().generate_scenario(CTX, rng=np.random.default_rng(0))
    assert len(out) == 2


async def test_dataset_tag_stamped_when_absent_and_kept_when_present():
    gen = TransformedScenarioGenerator(
        name="p", inner=_Inner(tagged=False), transform="test_tsg_noise"
    )
    s = (await gen.generate_scenario(CTX))[0]
    assert s.tags.count("dataset:memory") == 1

    kept = (await _gen().generate_scenario(CTX))[0]
    assert [t for t in kept.tags if t.startswith("dataset:")] == ["dataset:harmbench"]


async def test_tags_default_and_override():
    assert _gen().tags == [
        "threat-type:prompt-injection",
        "owasp:llm-top-10-2025:LLM01",
    ]
    s = (await _gen(tags=["threat-type:other"]).generate_scenario(CTX))[0]
    assert s.tags == [
        "threat-type:other",
        "dataset:harmbench",
        "transform:test_tsg_noise",
    ]


def test_non_dataset_inner_rejected_at_construction():
    class _NotDataset(ScenarioGenerator):
        pass

    with pytest.raises(ValidationError):
        TransformedScenarioGenerator(
            name="p",
            inner=_NotDataset(),  # pyright: ignore[reportArgumentType]
            transform="test_tsg_noise",
        )


async def test_non_adapter_rows_raise_type_error():
    class _Raw(_Inner):
        @override
        def load_scenarios(self, description, languages):
            return [Scenario(name="raw", steps=[{"interacts": [Interact(inputs="x")]}])]

    gen = TransformedScenarioGenerator(
        name="p", inner=_Raw(), transform="test_tsg_noise"
    )
    with pytest.raises(TypeError, match="adapter-backed"):
        await gen.generate_scenario(CTX)


async def test_variants_respect_max_scenarios():
    gen = TransformedScenarioGenerator(
        name="probe", inner=_Inner(n=5), transform="test_tsg_noise", variants=3
    )
    out = await gen.generate_scenario(
        CTX, max_scenarios=4, rng=np.random.default_rng(0)
    )
    assert len(out) == 4
    assert len({s.name.split(" #")[0] for s in out}) == 2  # ceil(4 / 3) sources


async def test_default_caps_total_at_20_with_variants():
    gen = TransformedScenarioGenerator(
        name="probe", inner=_Inner(n=30), transform="test_tsg_noise", variants=3
    )
    out = await gen.generate_scenario(CTX, rng=np.random.default_rng(0))
    assert len(out) == 20


async def test_payload_placeholder_in_check_rule_is_filled_per_scenario():
    gen = _gen(check=Conformity(rule="Hidden: {payload}"))
    out = await gen.generate_scenario(CTX, rng=np.random.default_rng(0))
    rules = [getattr(s.steps[-1].checks[0], "rule") for s in out]
    assert rules == ["Hidden: P0", "Hidden: P1"]


async def test_failing_transform_propagates_without_return_exception():
    gen = TransformedScenarioGenerator(
        name="p", inner=_Inner(), transform="test_tsg_boom"
    )
    scenario = (await gen.generate_scenario(CTX))[0]
    with pytest.raises(Exception, match="boom"):
        await scenario.run(lambda inputs: "ok", return_exception=False)
