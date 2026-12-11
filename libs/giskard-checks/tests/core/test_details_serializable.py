"""Result details stay serializable on the no-match and error paths."""

import json
from typing import Any

import pytest
from giskard.checks import (
    AnswerRelevance,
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
