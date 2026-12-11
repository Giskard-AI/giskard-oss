"""Comparison checks see plain data: models are dumped on both sides."""

import asyncio

import pytest
from giskard.checks import Equals, Interaction, Trace
from pydantic import BaseModel


class M(BaseModel):
    text: str


def _status(check, outputs):
    trace = Trace(interactions=[Interaction(inputs="q", outputs=outputs)])
    return asyncio.run(check.run(trace)).status.value


@pytest.mark.parametrize("selector", [{}, {"target_key": "trace.last.outputs"}])
@pytest.mark.parametrize(
    "expected",
    [M(text="a"), {"text": "a"}],
    ids=["model", "dict"],
)
def test_model_output_equals_model_or_dict(expected, selector):
    assert _status(Equals(expected_value=expected, **selector), M(text="a")) == "pass"


def test_model_output_differs():
    assert _status(Equals(expected_value=M(text="b")), M(text="a")) == "fail"


def test_models_inside_containers():
    assert _status(Equals(expected_value=[{"text": "a"}]), [M(text="a")]) == "pass"
    assert (
        _status(Equals(expected_value={"k": M(text="a")}), {"k": {"text": "a"}})
        == "pass"
    )


def test_set_equality_is_untouched():
    assert _status(Equals(expected_value={2, 1}), {1, 2}) == "pass"
