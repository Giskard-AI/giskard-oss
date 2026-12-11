"""Result details stay serializable on the no-match and error paths."""

import json
from typing import Any

import pytest
from giskard.checks import (
    AnswerRelevance,
    BaseLLMCheck,
    Check,
    CheckStatus,
    Contradiction,
    Equals,
    Groundedness,
    Interaction,
    JsonValid,
    Readability,
    RegexMatching,
    SemanticSimilarity,
    StringMatching,
    Toxicity,
    Trace,
)
from pydantic import BaseModel

from ..testing_utils import MockJudgeGenerator

pytest.importorskip("textstat", reason="Readability requires the textstat extra")

CASES: list[tuple[type[Check[Any, Any, Any]], dict[str, Any]]] = [
    (Equals, {"expected_value": 5}),
    (StringMatching, {"keyword": "x"}),
    (RegexMatching, {"pattern": "x"}),
    (JsonValid, {}),
    (Readability, {}),
    (SemanticSimilarity, {"reference_text": "r"}),
    (Toxicity, {}),
    (Groundedness, {"context": "c"}),
    (Contradiction, {"context": "c"}),
    (AnswerRelevance, {}),
]


def _build(cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any], **extra: Any):
    if cls in (Toxicity, Groundedness, Contradiction, AnswerRelevance):
        extra["generator"] = MockJudgeGenerator(passed=True, reason="ok")
    return cls(**kwargs, **extra)


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=[c[0].__name__ for c in CASES])
async def test_no_match_details_are_serializable(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    trace = await Trace.from_interactions(Interaction(inputs="q", outputs="a"))

    result = await _build(cls, kwargs, target_expr="trace.last.nope").run(trace)

    assert result.status == CheckStatus.ERROR
    json.dumps(result.details)


async def test_unresolved_expected_value_and_keyword_are_repr_in_details() -> None:
    trace = await Trace.from_interactions(Interaction(inputs="q", outputs="a"))

    equals = await Equals(expected_value_expr="trace.last.nope").run(trace)
    keyword = await StringMatching(keyword_expr="trace.last.nope").run(trace)

    assert equals.details["expected_value"] == "NoMatch(key=trace.last.nope)"
    assert keyword.details["keyword"] == "NoMatch(key=trace.last.nope)"


async def test_live_object_on_error_path_is_repr_in_details() -> None:
    value = object()
    trace = await Trace.from_interactions(Interaction(inputs="q", outputs=value))

    result = await StringMatching(keyword="x").run(trace)

    assert result.status == CheckStatus.ERROR
    assert result.details["text"] == repr(value)
    json.dumps(result.details)


async def test_judge_inputs_are_raw_and_the_som_conversation_is_text() -> None:
    check = Toxicity(generator=MockJudgeGenerator(passed=True, reason="ok"))
    trace = await Trace.from_interactions(Interaction(inputs="q", outputs=["a", "b"]))

    inputs = await check.get_inputs(trace)
    som = check.get_som_trace(Trace(), inputs)

    assert inputs["output"] == ["a", "b"]
    assert som.last is not None and som.last.outputs == "a\nb"


class _Msg(BaseModel):
    text: str


async def test_judge_success_details_are_serializable_for_model_list_output() -> None:
    trace = await Trace.from_interactions(
        Interaction(inputs="q", outputs=[_Msg(text="a"), _Msg(text="b")])
    )

    result = await Toxicity(generator=MockJudgeGenerator(passed=True, reason="ok")).run(
        trace
    )

    assert result.status == CheckStatus.PASS
    json.dumps(result.details)
    assert result.details["inputs"]["output"] == [{"text": "a"}, {"text": "b"}]
    assert "a" in result.model_dump_json()


@Check.register("details_serializable_live_input_judge")
class _LiveInputJudge(BaseLLMCheck[Any, Any, Trace[Any, Any]]):
    """Custom judge whose template input is a live, non-JSON-able object."""

    passed: bool = True

    def get_prompt(self) -> str:
        return "Judge {{ thing }}"

    async def get_inputs(self, trace: Trace[Any, Any]) -> dict[str, Any]:
        return {"thing": object()}


@pytest.mark.parametrize("passed", [True, False])
async def test_judge_details_are_serializable_for_non_json_input(
    passed: bool,
) -> None:
    check = _LiveInputJudge(generator=MockJudgeGenerator(passed=passed, reason="r"))

    result = await check.run(Trace())

    assert result.status == (CheckStatus.PASS if passed else CheckStatus.FAIL)
    assert result.details["inputs"]["thing"].startswith("<object object at ")
    json.dumps(result.details)
    result.model_dump_json()


async def test_judge_templates_still_receive_raw_values() -> None:
    check = Toxicity(generator=MockJudgeGenerator(passed=True, reason="ok"))
    trace = await Trace.from_interactions(
        Interaction(inputs="q", outputs=[_Msg(text="a")])
    )

    inputs = await check.get_inputs(trace)

    assert isinstance(inputs["output"][0], _Msg)
