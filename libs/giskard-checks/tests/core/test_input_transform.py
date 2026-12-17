from typing import override

import numpy as np
import pytest
from giskard.checks import InputTemplate, InputTransform, Pipe, Trace
from pydantic import TypeAdapter


class _Trace(Trace[str, str], frozen=True):
    def _repr_prompt_(self) -> str:
        return ""


@InputTransform.register("test_append")
class Append(InputTransform):
    suffix: str

    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text + self.suffix


@InputTransform.register("test_noise")
class Noise(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text + str(int(rng.integers(0, 1_000_000)))


@InputTransform.register("test_ann")
class ReadAnnotation(InputTransform):
    @override
    async def __call__(self, text: str, rng: np.random.Generator, trace: Trace) -> str:  # pyright: ignore[reportMissingTypeArgument]
        return text + str(trace.annotations["k"])


RNG = np.random.default_rng(0)


async def test_pipe_runs_steps_in_order():
    pipe = Pipe(steps=[Append(suffix="a"), Append(suffix="b")])
    assert await pipe("x", RNG, _Trace()) == "xab"


def test_or_flattens_pipes():
    a, b, c = Append(suffix="a"), Append(suffix="b"), Append(suffix="c")
    assert (a | b | c).steps == [a, b, c]
    assert (a | (b | c)).steps == [a, b, c]
    assert ((a | b) | (c | a)).steps == [a, b, c, a]


async def test_template_fills_text():
    assert (
        await InputTemplate(template="Decode: {text}")("hi", RNG, _Trace())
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
    pipe = Append(suffix="a") | InputTemplate(template="T {text}")
    data = pipe.model_dump(mode="json")
    assert data == {
        "kind": "pipe",
        "steps": [
            {"kind": "test_append", "suffix": "a"},
            {"kind": "input_template", "template": "T {text}"},
        ],
    }
    restored = TypeAdapter(InputTransform).validate_python(data)
    assert restored == pipe


def test_template_rejects_extra_field():
    with pytest.raises(ValueError):
        InputTemplate(template="x", bogus=1)  # pyright: ignore[reportCallIssue]


async def test_template_leaves_other_braces_alone():
    t = InputTemplate(template='{"q": "{text}", "x": {0.__class__}}')
    assert await t("hi", RNG, _Trace()) == '{"q": "hi", "x": {0.__class__}}'
