import os
from collections.abc import AsyncGenerator
from typing import override

import numpy as np
import pytest
from giskard.checks import (
    InputTemplate,
    InputTransform,
    Interact,
    Scenario,
    Trace,
    TransformedInput,
    WithSpy,
)
from giskard.checks.core.input_generator import InputGenerator
from giskard.checks.core.input_transform import _Pipe
from pydantic import BaseModel, TypeAdapter


class _Trace(Trace[str, str], frozen=True):
    def _repr_prompt_(self) -> str:
        return ""


@InputTransform.register("test_t_upper")
class Upper(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text.upper()


@InputTransform.register("test_t_noise")
class Noise(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text + str(int(rng.integers(0, 1_000_000)))


@InputTransform.register("test_t_ann")
class Ann(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text + str(trace.annotations["k"])


@InputTransform.register("test_t_boom")
class Boom(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        raise RuntimeError("boom")


async def collect(gen: AsyncGenerator[str, _Trace]) -> list[str]:
    return [x async for x in gen]


def test_ror_builds_transformed_and_or_appends():
    t = "x" >> Upper() >> InputTemplate(template="<{text}>")
    assert isinstance(t, TransformedInput)
    assert t.inputs == "x"
    assert isinstance(t.transform, _Pipe)
    assert [type(s) for s in t.transform.steps] == [Upper, InputTemplate]


async def test_string_input():
    assert await collect(("hi" >> Upper())(_Trace())) == ["HI"]


async def test_callable_input_gets_trace():
    t = TransformedInput(
        inputs=lambda trace: "n" + str(len(trace.interactions)), transform=Upper()
    )
    assert await collect(t(_Trace())) == ["N0"]


async def test_async_generator_function_multi_turn():
    async def gen() -> AsyncGenerator[str, None]:
        yield "a"
        yield "b"

    assert await collect(TransformedInput(inputs=gen, transform=Upper())(_Trace())) == [
        "A",
        "B",
    ]


async def test_input_generator_inner():
    @InputGenerator.register("test_t_inner")
    class Inner(InputGenerator[_Trace]):
        @override
        async def __call__(self, trace, input_type=None):  # pyright: ignore
            yield "p"
            yield "q"

    out = await collect(TransformedInput(inputs=Inner(), transform=Upper())(_Trace()))
    assert out == ["P", "Q"]


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        TransformedInput(inputs="x", transform="nope")  # pyright: ignore[reportArgumentType]


def test_string_shorthand_resolves():
    assert isinstance(
        TransformedInput(inputs="x", transform="test_t_upper").transform,  # pyright: ignore[reportArgumentType]
        Upper,
    )


async def test_non_string_input_raises():
    class M(BaseModel):
        a: str

    t = TransformedInput(inputs="x", transform=Upper())
    with pytest.raises(TypeError):
        await collect(t(_Trace(), M))  # pyright: ignore

    bad = TransformedInput(inputs=lambda: 3, transform=Upper())  # pyright: ignore
    with pytest.raises(TypeError):
        await collect(bad(_Trace()))


async def test_seed_reproducible_and_restarts_per_call():
    t = TransformedInput(inputs="x", transform=Noise(), seed=1)
    a, b = await collect(t(_Trace())), await collect(t(_Trace()))
    other = await collect(
        TransformedInput(inputs="x", transform=Noise(), seed=2)(_Trace())
    )
    assert a == b != other


async def test_transform_sees_annotations():
    t = "x" >> Ann()
    assert await collect(t(_Trace(annotations={"k": "v"}))) == ["xv"]


async def test_scenario_binds_target_and_records_transformed_input():
    seen: list[str] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    result = await (
        Scenario("s")
        .interact("hi" >> Upper() >> InputTemplate(template="<{text}>"))
        .run(target)
    )
    assert seen == ["<HI>"]
    assert result.final_trace.interactions[0].inputs == "<HI>"


async def test_failing_transform_errors_and_target_not_called():
    called: list[str] = []

    def target(inputs: str) -> str:
        called.append(inputs)
        return "ok"

    result = (
        await Scenario("s").interact("hi" >> Boom()).run(target, return_exception=True)
    )
    assert result.errored
    assert called == []


def test_ror_with_pipe():
    t = "x" >> (Upper() >> InputTemplate(template="<{text}>"))
    assert isinstance(t, TransformedInput)
    assert [type(s) for s in t.transform.steps] == [Upper, InputTemplate]  # pyright: ignore[reportAttributeAccessIssue]


async def test_callable_and_generators_through_scenario():
    async def gen() -> AsyncGenerator[str, None]:
        yield "a"
        yield "b"

    @InputGenerator.register("test_t_inner_sc")
    class Inner(InputGenerator[_Trace]):
        @override
        async def __call__(self, trace, input_type=None):  # pyright: ignore
            yield "p"
            yield "q"

    async def run(inputs):
        return await (
            Scenario("s")
            .interact(TransformedInput(inputs=inputs, transform=Upper()))
            .run(lambda inputs: "ok")
        )

    r = await run(lambda trace: "c")
    assert [i.inputs for i in r.final_trace.interactions] == ["C"]
    r = await run(gen)
    assert [i.inputs for i in r.final_trace.interactions] == ["A", "B"]
    r = await run(Inner())
    assert [i.inputs for i in r.final_trace.interactions] == ["P", "Q"]


async def test_interact_typed_outputs_through_transformed():
    result = await (
        Scenario("s")
        .extend(
            Interact(
                inputs="hi" >> Upper(),
                outputs=lambda inputs: "echo:" + inputs,  # pyright: ignore
            )
        )
        .run()
    )
    interaction = result.final_trace.interactions[0]
    assert interaction.inputs == "HI"
    assert interaction.outputs == "echo:HI"


def test_scenario_json_round_trip():
    s = Scenario("s").interact(
        TransformedInput(
            inputs="hi",
            transform=Upper() >> InputTemplate(template="D: {text}"),
            seed=42,
        )
    )
    dumped = s.model_dump(mode="json")
    step_inputs = dumped["steps"][0]["interacts"][0]["inputs"]
    assert step_inputs["kind"] == "transformed_input"
    assert step_inputs["transform"]["kind"] == "pipe"
    assert Scenario.model_validate(dumped).model_dump(mode="json") == dumped
    assert TypeAdapter(InputGenerator).validate_python(step_inputs) == TransformedInput(
        inputs="hi", transform=Upper() >> InputTemplate(template="D: {text}"), seed=42
    )


async def test_multiple_runs_restart_rng():
    outs: list[str] = []

    def target(inputs: str) -> str:
        outs.append(inputs)
        return "ok"

    await (
        Scenario("s")
        .interact(TransformedInput(inputs="x", transform=Noise(), seed=3))
        .run(target, multiple_runs=2)
    )
    assert len(outs) == 2 and outs[0] == outs[1]


def test_interact_accepts_transformed():
    assert isinstance(Interact(inputs="x" >> Upper()).inputs, TransformedInput)


async def test_scenario_annotations_reach_transform():
    seen: list[str] = []

    def target(inputs: str) -> str:
        seen.append(inputs)
        return "ok"

    await Scenario("s").with_annotations({"k": "v"}).interact("x" >> Ann()).run(target)
    assert seen == ["xv"]


def _spied(inputs: str) -> str:
    os.getcwd()
    return inputs


async def test_with_spy_around_transformed_interact():
    result = await (
        Scenario("s")
        .extend(
            WithSpy(
                interaction_generator=Interact(
                    inputs=TransformedInput(inputs="x", transform=Noise(), seed=3),
                    outputs=_spied,
                ),
                target="os.getcwd",
            )
        )
        .run()
    )
    interaction = result.final_trace.interactions[0]
    assert interaction.inputs.startswith("x")
    assert interaction.metadata["os.getcwd"]["call_count"] == 1


async def test_one_of_multi_turn_picks_per_turn_and_is_seeded():
    async def gen() -> AsyncGenerator[str, None]:
        for _ in range(40):
            yield "a"

    @InputTransform.register("test_t_star")
    class Star(InputTransform):
        @override
        async def __call__(
            self,
            text: str,
            rng: np.random.Generator,
            trace: Trace,  # pyright: ignore[reportMissingTypeArgument]
        ) -> str:
            return text + "*"

    def make(seed: int) -> TransformedInput[_Trace]:
        return TransformedInput(inputs=gen, transform=Upper() | Star(), seed=seed)

    out = await collect(make(0)(_Trace()))
    assert len(out) == 40
    assert set(out) == {"A", "a*"}  # both choices used across turns
    assert out == await collect(make(0)(_Trace()))  # same seed, same picks
    assert out != await collect(make(1)(_Trace()))
