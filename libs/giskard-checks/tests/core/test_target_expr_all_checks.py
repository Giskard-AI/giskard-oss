"""Every check with ``target_key`` also accepts ``target_expr``."""

from typing import Any, ClassVar

import numpy as np
import pytest
from giskard.agents.embeddings.base import BaseEmbeddingModel, EmbeddingParams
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
    RegoPolicy,
    SemanticSimilarity,
    StringMatching,
    Toxicity,
    Trace,
)
from pydantic import ValidationError

from ..testing_utils import MockJudgeGenerator

pytest.importorskip("textstat", reason="Readability requires the textstat extra")
pytest.importorskip("regorus", reason="RegoPolicy requires the regorus extra")

_POLICY = "package giskard\ndefault allow = false\nallow if { input.ok }\n"

CASES: list[tuple[type[Check[Any, Any, Any]], dict[str, Any]]] = [
    (Equals, {"expected_value": 5}),
    (StringMatching, {"keyword": "x"}),
    (RegexMatching, {"pattern": "x"}),
    (JsonValid, {}),
    (Readability, {}),
    (RegoPolicy, {"policy": _POLICY, "rule": "data.giskard.allow"}),
    (SemanticSimilarity, {}),
    (Toxicity, {}),
    (Groundedness, {}),
    (Contradiction, {}),
    (AnswerRelevance, {}),
]
IDS = [case[0].__name__ for case in CASES]
EXPR = "trace.interactions[0].outputs"


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
def test_target_expr_round_trips_and_is_omitted_when_unset(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    check = cls(target_expr=EXPR, **kwargs)  # pyright: ignore[reportCallIssue]

    assert check.model_dump(mode="json")["target_expr"] == EXPR
    # Dumps, not instances: RegoPolicy's private engine breaks ``==``.
    assert cls.model_validate(check.model_dump()).model_dump() == check.model_dump()
    assert cls.model_validate_json(check.model_dump_json()).model_dump() == (
        check.model_dump()
    )
    assert "target_expr" not in cls(**kwargs).model_dump(mode="json")


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
@pytest.mark.parametrize("key", ["trace.last.metadata.x", "trace.last.outputs"])
def test_target_expr_with_an_explicit_target_key_is_rejected(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any], key: str
) -> None:
    # The default key value counts too: explicitness is what conflicts.
    with pytest.raises(ValidationError, match="target_expr"):
        cls(target_expr=EXPR, target_key=key, **kwargs)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValidationError, match="target_expr"):
        cls.model_validate({**kwargs, "target_expr": EXPR, "target_key": key})


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
def test_old_dump_with_target_key_still_loads(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    old_dump = {**cls(**kwargs).model_dump(), "target_key": "trace.last.outputs"}

    check = cls.model_validate(old_dump)

    assert check.target_key == "trace.last.outputs"  # pyright: ignore[reportAttributeAccessIssue]
    assert "target_expr" not in check.model_fields_set


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
def test_default_constructed_dump_omits_key_and_expr(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    dump = cls(**kwargs).model_dump(mode="json")

    assert "target_key" not in dump
    assert "target_expr" not in dump


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
def test_subclass_can_override_the_default_target_expr(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    class Custom(cls):
        default_target_expr: ClassVar[str] = EXPR

    assert Custom(**kwargs).default_target_expr == EXPR


async def test_subclass_default_expr_is_what_gets_resolved() -> None:
    class FirstOutput(Equals):  # pyright: ignore[reportMissingTypeArgument]
        default_target_expr: ClassVar[str] = EXPR

    trace = await _trace("a", "b")

    assert (await FirstOutput(expected_value="a").run(trace)).status == (
        CheckStatus.PASS
    )
    assert (await Equals(expected_value="a").run(trace)).status == CheckStatus.FAIL


async def _trace(first: object, last: object) -> Trace:  # pyright: ignore[reportMissingTypeArgument]
    return await Trace.from_interactions(
        Interaction(inputs="q", outputs=first),
        Interaction(inputs="q", outputs=last),
    )


# Each case: check built with target_expr=EXPR, trace whose first output is
# good and last output is bad. The default key would hit "last".


async def test_equals() -> None:
    trace = await _trace("a", "b")
    assert (
        await Equals(expected_value="a", target_expr=EXPR).run(trace)
    ).status == CheckStatus.PASS


async def test_string_and_regex_matching() -> None:
    trace = await _trace("has x", "nope")
    s = await StringMatching(keyword="x", target_expr=EXPR).run(trace)
    r = await RegexMatching(pattern="x", target_expr=EXPR).run(trace)
    assert s.status == r.status == CheckStatus.PASS


async def test_readability() -> None:
    trace = await _trace("A short plain sentence.", 5)
    result = await Readability(target_expr=EXPR).run(trace)
    assert result.status == CheckStatus.PASS


async def test_rego_policy() -> None:
    trace = await _trace({"ok": True}, {"ok": False})
    result = await RegoPolicy(
        policy=_POLICY, rule="data.giskard.allow", target_expr=EXPR
    ).run(trace)
    assert result.status == CheckStatus.PASS


async def test_semantic_similarity() -> None:
    embedded: list[list[str]] = []

    class Recording(BaseEmbeddingModel):
        async def _embed(
            self, texts: list[str], params: EmbeddingParams | None = None
        ) -> list[np.ndarray]:
            embedded.append(list(texts))
            return [np.array([1.0, 0.0]) for _ in texts]

    trace = await _trace("first", "last")
    result = await SemanticSimilarity(
        embedding_model=Recording(), reference_text="r", target_expr=EXPR
    ).run(trace)

    assert result.status == CheckStatus.PASS
    assert embedded == [["first", "r"]]


async def test_judges_resolve_the_subject_through_target_expr() -> None:
    trace = await _trace("first", "last")
    gen = MockJudgeGenerator(passed=True, reason="ok")

    for check, field in [
        (Toxicity(generator=gen, target_expr=EXPR), "output"),
        (Groundedness(generator=gen, context="c", target_expr=EXPR), "answer"),
        (Contradiction(generator=gen, context="c", target_expr=EXPR), "answer"),
        (AnswerRelevance(generator=gen, target_expr=EXPR), "answer"),
    ]:
        assert (await check.get_inputs(trace))[field] == "first"
        assert (await check.run(trace)).status == CheckStatus.PASS


async def test_direct_value_beats_target_expr() -> None:
    trace = await _trace("first", "last")
    gen = MockJudgeGenerator(passed=True, reason="ok")

    assert (
        await StringMatching(text="direct x", keyword="x", target_expr=EXPR).run(trace)
    ).details["text"] == "direct x"
    inputs = await Groundedness(
        generator=gen, answer="direct", context="c", target_expr=EXPR
    ).get_inputs(trace)
    assert inputs["answer"] == "direct"


@pytest.mark.parametrize(("cls", "kwargs"), CASES, ids=IDS)
async def test_unresolved_target_expr_is_an_error_naming_the_expression(
    cls: type[Check[Any, Any, Any]], kwargs: dict[str, Any]
) -> None:
    source = "trace.last.nope"
    extra: dict[str, Any] = {}
    if issubclass(cls, (Toxicity, Groundedness, Contradiction, AnswerRelevance)):
        extra = {"generator": MockJudgeGenerator(passed=True, reason="ok")}
    if issubclass(cls, (Groundedness, Contradiction)):
        extra["context"] = "c"
    if issubclass(cls, SemanticSimilarity):
        extra["reference_text"] = "r"
    trace = await _trace("a", "b")

    result = await cls(target_expr=source, **kwargs, **extra).run(trace)  # pyright: ignore[reportCallIssue]

    assert result.status == CheckStatus.ERROR
    assert result.message is not None and source in result.message
