from typing import Any, override

import numpy as np
import pytest
from giskard.checks import InputTransform, StrInputTemplate, Trace
from giskard.checks.core.input_transform import _OneOf, _Pipe
from pydantic import TypeAdapter


class _Trace(Trace[str, str], frozen=True):
    def _repr_prompt_(self) -> str:
        return ""


@InputTransform.register("test_append")
class Append(InputTransform[str, str]):
    suffix: str

    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return text + self.suffix


@InputTransform.register("test_noise")
class Noise(InputTransform[str, str]):
    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return text + str(int(rng.integers(0, 1_000_000)))


@InputTransform.register("test_ann")
class ReadAnnotation(InputTransform[str, str]):
    @override
    async def __call__(
        self, text: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> str:
        return text + str(trace.annotations["k"])


RNG = np.random.default_rng(0)


async def test_pipe_runs_steps_in_order():
    pipe = _Pipe(steps=[Append(suffix="a"), Append(suffix="b")])
    assert await pipe("x", RNG, _Trace()) == "xab"


def test_or_flattens_pipes():
    a, b, c = Append(suffix="a"), Append(suffix="b"), Append(suffix="c")
    assert (a >> b >> c).steps == [a, b, c]
    assert (a >> (b >> c)).steps == [a, b, c]
    assert ((a >> b) >> (c >> a)).steps == [a, b, c, a]


async def test_template_fills_text():
    assert (
        await StrInputTemplate(template="Decode: {text}")("hi", RNG, _Trace())
        == "Decode: hi"
    )


async def test_seeded_rng_reproducible():
    n = Noise()
    r1 = await n("x", np.random.default_rng(1), _Trace())
    r2 = await n("x", np.random.default_rng(1), _Trace())
    r3 = await n("x", np.random.default_rng(2), _Trace())
    assert r1 == r2 != r3


async def test_transform_reads_trace_annotations():
    trace = _Trace(annotations={"k": "v"})
    assert await ReadAnnotation()("x", RNG, trace) == "xv"


def test_json_round_trip():
    pipe = Append(suffix="a") >> StrInputTemplate(template="T {text}")
    data = pipe.model_dump(mode="json")
    assert data == {
        "kind": "pipe",
        "steps": [
            {"kind": "test_append", "suffix": "a"},
            {"kind": "str_input_template", "template": "T {text}"},
        ],
    }
    restored = TypeAdapter(InputTransform).validate_python(data)
    assert restored == pipe


def test_template_rejects_extra_field():
    with pytest.raises(ValueError):
        StrInputTemplate(template="x", bogus=1)  # pyright: ignore[reportCallIssue]


async def test_template_leaves_other_braces_alone():
    t = StrInputTemplate(template='{"q": "{text}", "x": {0.__class__}}')
    assert await t("hi", RNG, _Trace()) == '{"q": "hi", "x": {0.__class__}}'


def test_or_builds_flat_one_of_and_binds_looser_than_rshift():
    a, b, c = Append(suffix="a"), Append(suffix="b"), Append(suffix="c")
    assert (a | b | c).choices == [a, b, c]
    assert (a >> b | c).choices == [_Pipe(steps=[a, b]), c]
    assert (a >> (b | c)).steps == [a, _OneOf(choices=[b, c])]


async def test_one_of_picks_each_choice_and_is_seeded():
    one_of = Append(suffix="a") | Append(suffix="b")
    rng = np.random.default_rng(0)
    seen = {await one_of("x", rng, _Trace()) for _ in range(30)}
    assert seen == {"xa", "xb"}
    r1 = await one_of("x", np.random.default_rng(3), _Trace())
    assert r1 == await one_of("x", np.random.default_rng(3), _Trace())


def test_one_of_json_round_trip_and_rejects_empty():
    one_of = Append(suffix="a") >> (Append(suffix="b") | Noise())
    data = one_of.model_dump(mode="json")
    assert data["steps"][1]["kind"] == "one_of"
    assert TypeAdapter(InputTransform).validate_python(data) == one_of
    with pytest.raises(ValueError):
        _OneOf(choices=[])


def test_inputs_rshift_then_or_raises_clear_error():
    with pytest.raises(TypeError, match=r"inputs >> \(A \| B\)"):
        "x" >> Append(suffix="a") | Append(suffix="b")  # pyright: ignore[reportUnusedExpression]


async def test_one_of_chain_is_uniform_over_all_choices():
    a, b, c = Append(suffix="a"), Append(suffix="b"), Append(suffix="c")
    for one_of in (a | b | c, (a | b) | c, a | (b | c)):
        rng = np.random.default_rng(0)
        counts = {"xa": 0, "xb": 0, "xc": 0}
        for _ in range(3000):
            counts[await one_of("x", rng, _Trace())] += 1
        assert all(900 < n < 1100 for n in counts.values()), counts


def test_template_requires_text_placeholder():
    with pytest.raises(ValueError, match="text"):
        StrInputTemplate(template="Decode: {txt}")


def test_pipe_rejects_empty_steps():
    with pytest.raises(ValueError):
        _Pipe(steps=[])


@InputTransform.register("test_to_int")
class ToInt(InputTransform[str, int]):
    @override
    async def __call__(
        self, value: str, rng: np.random.Generator, trace: Trace[Any, Any]
    ) -> int:
        return len(value)


async def test_one_of_output_type_is_the_union():
    one_of: InputTransform[str, str | int] = Append(suffix="a") | ToInt()
    seen = {
        type(await one_of("x", np.random.default_rng(s), _Trace())) for s in range(20)
    }
    assert seen == {str, int}
