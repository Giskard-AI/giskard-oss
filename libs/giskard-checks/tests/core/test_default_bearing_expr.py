"""Default-bearing inputs (context, question, reference_text, answer) accept ``*_expr``.

Resolution order: direct value > ``*_expr`` > ``*_key`` > default. The direct
value wins silently; ``*_expr`` together with ``*_key`` is a construction error.
"""

from typing import Any, ClassVar

import numpy as np
import pytest
from giskard.agents.embeddings.base import BaseEmbeddingModel, EmbeddingParams
from giskard.checks import (
    AnswerRelevance,
    CheckStatus,
    Contradiction,
    Groundedness,
    Interaction,
    SemanticSimilarity,
    Toxicity,
    Trace,
)
from pydantic import ValidationError

from ..testing_utils import MockJudgeGenerator


async def _trace() -> Trace:  # pyright: ignore[reportMissingTypeArgument]
    return await Trace.from_interactions(
        Interaction(
            inputs="first q",
            outputs="first a",
            metadata={"context": "default ctx", "alt": "alt ctx", "ref": "alt ref"},
        )
    )


def _judge() -> MockJudgeGenerator:
    return MockJudgeGenerator(passed=True, reason="ok")


CONTEXT_JUDGES = [Groundedness, Contradiction]


@pytest.mark.parametrize("cls", CONTEXT_JUDGES)
async def test_context_expr_resolves_end_to_end(cls: Any) -> None:
    result = await cls(generator=_judge(), context_expr="trace.last.metadata.alt").run(
        await _trace()
    )

    assert result.status == CheckStatus.PASS
    assert result.details["inputs"]["context"] == "alt ctx"


@pytest.mark.parametrize("cls", CONTEXT_JUDGES)
async def test_direct_context_beats_context_expr_silently(cls: Any) -> None:
    result = await cls(
        generator=_judge(), context="direct ctx", context_expr="trace.last.metadata.alt"
    ).run(await _trace())

    assert result.status == CheckStatus.PASS
    assert result.details["inputs"]["context"] == "direct ctx"


@pytest.mark.parametrize("cls", CONTEXT_JUDGES)
def test_context_expr_with_context_key_is_rejected(cls: Any) -> None:
    with pytest.raises(ValidationError, match="context_expr"):
        cls(
            context_expr="trace.last.metadata.alt",
            context_key="trace.last.metadata.context",
        )


@pytest.mark.parametrize("cls", CONTEXT_JUDGES)
async def test_context_key_still_resolves(cls: Any) -> None:
    result = await cls(generator=_judge(), context_key="trace.last.metadata.alt").run(
        await _trace()
    )

    assert result.details["inputs"]["context"] == "alt ctx"
    # Neither field set: the default path still reads metadata.context.
    default = await cls(generator=_judge()).run(await _trace())
    assert default.details["inputs"]["context"] == "default ctx"


@pytest.mark.parametrize("cls", CONTEXT_JUDGES)
async def test_unresolved_context_expr_is_an_error_without_judge_call(
    cls: Any,
) -> None:
    gen = _judge()
    result = await cls(generator=gen, context_expr="trace.last.metadata.nope").run(
        await _trace()
    )

    assert result.status == CheckStatus.ERROR
    assert result.message is not None and "trace.last.metadata.nope" in result.message
    assert gen.calls == []


# --- question ---------------------------------------------------------------


async def test_question_expr_resolves_end_to_end() -> None:
    trace = await Trace.from_interactions(
        Interaction(inputs="q1", outputs="a1", metadata={"q": "custom q"})
    )
    result = await AnswerRelevance(
        generator=_judge(), question_expr="trace.last.metadata.q"
    ).run(trace)

    assert result.status == CheckStatus.PASS
    assert result.details["inputs"]["question"] == "custom q"


async def test_direct_question_beats_question_expr_silently() -> None:
    result = await AnswerRelevance(
        generator=_judge(),
        question="direct q",
        question_expr="trace.last.metadata.nope",
    ).run(await _trace())

    assert result.status == CheckStatus.PASS
    assert result.details["inputs"]["question"] == "direct q"


def test_question_expr_with_question_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="question_expr"):
        AnswerRelevance(
            question_expr="trace.last.inputs", question_key="trace.last.inputs"
        )


async def test_unresolved_question_expr_is_an_error_without_judge_call() -> None:
    gen = _judge()
    result = await AnswerRelevance(
        generator=gen, question_expr="trace.last.metadata.nope"
    ).run(await _trace())

    assert result.status == CheckStatus.ERROR
    assert result.message is not None and "trace.last.metadata.nope" in result.message
    assert gen.calls == []


# --- answer (direct value vs target_expr) -------------------------------------


@pytest.mark.parametrize(
    ("make", "field"),
    [
        (lambda **kw: Toxicity(output="direct", **kw), "output"),
        (lambda **kw: Groundedness(answer="direct", context="c", **kw), "answer"),
        (lambda **kw: Contradiction(answer="direct", context="c", **kw), "answer"),
        (lambda **kw: AnswerRelevance(answer="direct", **kw), "answer"),
    ],
    ids=["Toxicity", "Groundedness", "Contradiction", "AnswerRelevance"],
)
async def test_direct_answer_beats_target_expr_silently(make: Any, field: str) -> None:
    result = await make(generator=_judge(), target_expr="trace.last.metadata.nope").run(
        await _trace()
    )

    assert result.status == CheckStatus.PASS
    assert result.details["inputs"][field] == "direct"


# --- judges resolve each value once -------------------------------------------


class _CountingTrace(Trace, frozen=True):  # pyright: ignore[reportMissingTypeArgument]
    reads: ClassVar[int] = 0

    @property
    def counted(self) -> str:
        type(self).reads += 1
        return "counted"


@pytest.mark.parametrize(
    ("make", "reads"),
    [
        (lambda: Toxicity(target_expr="trace.counted"), 1),
        (lambda: Groundedness(context="c", target_expr="trace.counted"), 1),
        (lambda: Contradiction(context="c", target_expr="trace.counted"), 1),
        (lambda: Groundedness(answer="a", context_expr="trace.counted"), 1),
        (
            lambda: AnswerRelevance(
                question_expr="trace.counted", target_expr="trace.counted"
            ),
            2,
        ),
    ],
    ids=[
        "Toxicity",
        "Groundedness-answer",
        "Contradiction-answer",
        "Groundedness-context",
        "AnswerRelevance",
    ],
)
async def test_judges_resolve_each_input_once(make: Any, reads: int) -> None:
    _CountingTrace.reads = 0
    trace = _CountingTrace(interactions=[Interaction(inputs="q", outputs="a")])
    check = make()
    check = check.model_copy(update={"generator": _judge()})

    assert (await check.run(trace)).status == CheckStatus.PASS
    assert _CountingTrace.reads == reads


# --- reference_text -----------------------------------------------------------


class _Recording(BaseEmbeddingModel):
    embedded: list[list[str]] = []

    async def _embed(
        self, texts: list[str], params: EmbeddingParams | None = None
    ) -> list[np.ndarray]:
        self.embedded.append(list(texts))
        return [np.array([1.0, 0.0]) for _ in texts]


def _similarity(**kwargs: Any) -> tuple[SemanticSimilarity[Any, Any, Any], _Recording]:
    model = _Recording(embedded=[])
    return SemanticSimilarity(embedding_model=model, **kwargs), model


async def test_reference_text_expr_resolves_end_to_end() -> None:
    check, model = _similarity(reference_text_expr="trace.last.metadata.ref")

    assert (await check.run(await _trace())).status == CheckStatus.PASS
    assert model.embedded == [["first a", "alt ref"]]


async def test_direct_reference_text_beats_reference_text_expr_silently() -> None:
    check, model = _similarity(
        reference_text="direct ref", reference_text_expr="trace.last.metadata.ref"
    )

    assert (await check.run(await _trace())).status == CheckStatus.PASS
    assert model.embedded == [["first a", "direct ref"]]


def test_reference_text_expr_with_reference_text_key_is_rejected() -> None:
    with pytest.raises(ValidationError, match="reference_text_expr"):
        SemanticSimilarity(
            reference_text_expr="trace.last.metadata.ref",
            reference_text_key="trace.last.metadata.ref",
        )


async def test_unresolved_reference_text_expr_is_an_error_naming_it() -> None:
    check, model = _similarity(reference_text_expr="trace.last.metadata.nope")
    result = await check.run(await _trace())

    assert result.status == CheckStatus.ERROR
    assert result.message is not None and "trace.last.metadata.nope" in result.message
    assert model.embedded == []


async def test_reference_text_key_still_resolves() -> None:
    check, model = _similarity(reference_text_key="trace.last.metadata.ref")

    assert (await check.run(await _trace())).status == CheckStatus.PASS
    assert model.embedded == [["first a", "alt ref"]]


@pytest.mark.parametrize(
    ("cls", "field"),
    [
        (Groundedness, "context_expr"),
        (Contradiction, "context_expr"),
        (AnswerRelevance, "question_expr"),
        (SemanticSimilarity, "reference_text_expr"),
    ],
)
def test_expr_round_trips_and_is_omitted_when_unset(cls: Any, field: str) -> None:
    check = cls(**{field: "trace.last.metadata.alt"})
    dumped = check.model_dump(mode="json")

    assert dumped[field] == "trace.last.metadata.alt"
    assert cls.model_validate(dumped).model_dump() == check.model_dump()
    assert field not in cls().model_dump(mode="json")
