from typing import cast

import numpy as np
import pytest
from giskard.agents.embeddings.base import BaseEmbeddingModel, EmbeddingParams
from giskard.checks import (
    Check,
    CheckStatus,
    Interaction,
    Not,
    SemanticSimilarity,
    Trace,
)
from giskard.checks.builtin.semantic_similarity import cosine_similarity
from giskard.checks.core.extraction import NoMatch


@BaseEmbeddingModel.register("mock")
class MockEmbeddingModel(BaseEmbeddingModel):
    """Mock embedding model that returns predictable embeddings."""

    embeddings: dict[str, list[float]]

    async def _embed(
        self, texts: list[str], params: EmbeddingParams | None = None
    ) -> list[np.ndarray]:
        """Return predefined embeddings based on text content."""
        result = []
        for text in texts:
            if text in self.embeddings:
                result.append(np.array(self.embeddings[text]))
            else:
                # Default: return a simple vector based on text length
                result.append(np.array([float(len(text)), 1.0, 0.5]))
        return result


def _recording_embedding_model(
    embedded: list[list[str]],
) -> BaseEmbeddingModel:
    """Embed mock that records texts without touching the kind registry.

    Do not use ``@BaseEmbeddingModel.register`` here: a kind registered inside
    a test body raises ``ValueError`` on the second run in the same process.
    Direct injection does not require a registered kind.
    """

    class RecordingEmbeddingModel(BaseEmbeddingModel):
        async def _embed(
            self, texts: list[str], params: EmbeddingParams | None = None
        ) -> list[np.ndarray]:
            embedded.append(list(texts))
            return [np.array([1.0, 0.0, 0.0]) for _ in texts]

    return RecordingEmbeddingModel()


def serialization_roundtrip[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    similarity: SemanticSimilarity[InputType, OutputType, TraceType],
) -> SemanticSimilarity[InputType, OutputType, TraceType]:
    check = Check.model_validate(similarity.model_dump())
    assert isinstance(check, SemanticSimilarity)
    return cast(SemanticSimilarity[InputType, OutputType, TraceType], check)


def test_cosine_similarity_identical_vectors() -> None:
    """Test cosine similarity with identical vectors."""
    vec = np.array([1.0, 2.0, 3.0])
    similarity = cosine_similarity(vec, vec)
    assert np.isclose(similarity, 1.0)


def test_cosine_similarity_orthogonal_vectors() -> None:
    """Test cosine similarity with orthogonal vectors."""
    vec_a = np.array([1.0, 0.0, 0.0])
    vec_b = np.array([0.0, 1.0, 0.0])
    similarity = cosine_similarity(vec_a, vec_b)
    assert np.isclose(similarity, 0.0)


def test_cosine_similarity_opposite_vectors() -> None:
    """Test cosine similarity with opposite vectors."""
    vec_a = np.array([1.0, 2.0, 3.0])
    vec_b = np.array([-1.0, -2.0, -3.0])
    similarity = cosine_similarity(vec_a, vec_b)
    assert np.isclose(similarity, -1.0)


def test_cosine_similarity_similar_vectors() -> None:
    """Test cosine similarity with similar but not identical vectors."""
    vec_a = np.array([1.0, 2.0, 3.0])
    vec_b = np.array([1.1, 2.1, 2.9])
    similarity = cosine_similarity(vec_a, vec_b)
    assert similarity > 0.99  # Very similar


def test_cosine_similarity_null_vector_raises_error() -> None:
    """Test that null vectors raise an error."""
    vec_a = np.array([1.0, 2.0, 3.0])
    vec_b = np.array([0.0, 0.0, 0.0])
    with pytest.raises(
        ValueError, match="Cannot calculate cosine similarity for null vectors"
    ):
        _ = cosine_similarity(vec_a, vec_b)


@pytest.mark.parametrize("negated", [False, True])
async def test_run_returns_error_for_nonfinite_similarity(negated: bool) -> None:
    from giskard.checks import Not

    check = SemanticSimilarity(
        embedding_model=MockEmbeddingModel(
            embeddings={"answer": [float("nan"), 1.0], "reference": [1.0, 0.0]}
        ),
        reference_text="reference",
    )
    trace = Trace(interactions=[Interaction(inputs="question", outputs="answer")])

    check_to_run = Not(check=check) if negated else check
    result = await check_to_run.run(trace)

    assert result.status == CheckStatus.ERROR
    assert result.message and "not finite" in result.message


async def test_run_returns_success() -> None:
    """Test semantic similarity check passes when similarity is above threshold."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "The Eiffel Tower is in Paris.": [1.0, 0.9, 0.8],
            "Paris is home to the Eiffel Tower.": [0.95, 0.92, 0.85],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.95,
        reference_text="Paris is home to the Eiffel Tower.",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "Where is the Eiffel Tower?"},
        outputs={"response": "The Eiffel Tower is in Paris."},
    )
    result = await check.run(Trace(interactions=[interaction]))
    assert result.status == CheckStatus.PASS
    assert "similarity" in result.details
    assert result.details["similarity"] > 0.95
    assert result.details["threshold"] == 0.95
    assert "The Eiffel Tower is in Paris." in result.details["actual_answer"]
    assert "Paris is home to the Eiffel Tower." in result.details["reference_text"]


async def test_run_returns_failure() -> None:
    """Test semantic similarity check fails when similarity is below threshold."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "The Eiffel Tower is in Paris.": [1.0, 0.0, 0.0],
            "Tokyo is the capital of Japan.": [0.0, 1.0, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.95,
        reference_text="Tokyo is the capital of Japan.",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "Where is the Eiffel Tower?"},
        outputs={"response": "The Eiffel Tower is in Paris."},
    )
    result = await check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.FAIL
    assert "similarity" in result.details
    assert result.details["similarity"] < 0.95
    assert result.details["threshold"] == 0.95


async def test_reference_text_from_trace() -> None:
    """Test that reference text can be extracted from trace."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "AI is artificial intelligence.": [1.0, 0.9, 0.8],
            "Artificial intelligence is AI.": [0.98, 0.92, 0.82],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.90,
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "What is AI?"},
        outputs={"response": "AI is artificial intelligence."},
        metadata={"reference_text": "Artificial intelligence is AI."},
    )
    result = await check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.PASS
    assert "Artificial intelligence is AI." in result.details["reference_text"]


async def test_direct_reference_text_priority() -> None:
    """Test that direct reference_text takes priority over trace extraction."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Direct reference": [1.0, 0.0, 0.0],
            "Test answer": [0.95, 0.1, 0.0],
            "Trace reference": [0.0, 1.0, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        reference_text="Direct reference",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "Test"},
        outputs={"response": "Test answer"},
        metadata={"reference_text": "Trace reference"},
    )
    result = await check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.PASS
    assert result.details["reference_text"] == "Direct reference"


async def test_custom_actual_answer_key() -> None:
    """Test using custom key to extract actual answer."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Custom answer": [1.0, 0.9, 0.8],
            "Reference": [0.95, 0.92, 0.85],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.90,
        reference_text="Reference",
        target_key="trace.last.outputs.custom_field",
    )
    interaction = Interaction(
        inputs={"query": "Test"},
        outputs={"custom_field": "Custom answer", "response": "Other answer"},
    )
    result = await check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.PASS
    assert result.details["actual_answer"] == "Custom answer"


async def test_custom_reference_text_key() -> None:
    """Test using custom key to extract reference text."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.9, 0.8],
            "Custom reference": [0.95, 0.92, 0.85],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.90,
        reference_text_key="trace.last.metadata.custom_ref",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "Test"},
        outputs={"response": "Answer"},
        metadata={"custom_ref": "Custom reference"},
    )
    result = await check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.PASS
    assert result.details["reference_text"] == "Custom reference"


async def test_threshold_variations() -> None:
    """Test different threshold values."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Text A": [1.0, 0.5, 0.3],
            "Text B": [0.9, 0.6, 0.4],
        }
    )

    # Calculate expected similarity
    vec_a = np.array([1.0, 0.5, 0.3])
    vec_b = np.array([0.9, 0.6, 0.4])
    expected_similarity = cosine_similarity(vec_a, vec_b)

    # Test with low threshold (should pass)
    check_low = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.5,
        reference_text="Text B",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(inputs={}, outputs={"response": "Text A"})
    result = await check_low.run(Trace(interactions=[interaction]))
    assert result.status == CheckStatus.PASS

    # Test with high threshold (should fail if similarity < threshold)
    check_high = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.999,
        reference_text="Text B",
        target_key="trace.last.outputs.response",
    )
    result = await check_high.run(Trace(interactions=[interaction]))
    if expected_similarity < 0.999:
        assert result.status == CheckStatus.FAIL
    else:
        assert result.status == CheckStatus.PASS


async def test_using_trace_last() -> None:
    """Test that check uses trace.last to get the most recent interaction."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "First answer": [1.0, 0.0, 0.0],
            "Second answer": [0.9, 0.1, 0.0],
            "Reference": [0.85, 0.15, 0.0],
        }
    )
    interaction1 = Interaction(
        inputs={"query": "First"},
        outputs={"response": "First answer"},
    )
    interaction2 = Interaction(
        inputs={"query": "Second"},
        outputs={"response": "Second answer"},
    )
    trace = Trace(interactions=[interaction1, interaction2])

    # Verify trace.last points to the last interaction
    assert trace.last is not None
    assert trace.last == interaction2

    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        reference_text="Reference",
        target_key="trace.last.outputs.response",
    )
    result = await check.run(trace)

    # Should use the second interaction's answer
    assert result.status == CheckStatus.PASS
    assert "Second answer" in result.details["actual_answer"]


async def test_empty_trace() -> None:
    """Test behavior with empty trace."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "None": [1.0, 0.0, 0.0],
            "Reference": [0.9, 0.1, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        reference_text="Reference",
    )
    result = await check.run(Trace())

    # When trace is empty, resolve returns NoMatch which causes check to error
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for actual answer key 'trace.last.outputs'." in result.message
    )
    assert isinstance(result.details["actual_answer"], NoMatch)


async def test_custom_embedding_model_preserved_after_serialization_roundtrip() -> None:
    """Custom embedding model is preserved across model_dump/model_validate (fixes #2292)."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.9, 0.8],
            "Reference": [0.95, 0.92, 0.85],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.92,
        reference_text="Reference",
        target_key="trace.last.outputs.response",
    )
    roundtrip_check = serialization_roundtrip(check)

    # Embedding model is preserved by roundtrip (no manual re-attachment needed)
    assert roundtrip_check.embedding_model is not None
    assert isinstance(roundtrip_check.embedding_model, MockEmbeddingModel)
    assert roundtrip_check.embedding_model.embeddings == embedding_model.embeddings

    interaction = Interaction(inputs={}, outputs={"response": "Answer"})
    result = await roundtrip_check.run(Trace(interactions=[interaction]))
    assert result.status == CheckStatus.PASS
    assert result.details["threshold"] == 0.92


async def test_serialization_roundtrip() -> None:
    """Test that check can be serialized and deserialized."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.9, 0.8],
            "Reference": [0.95, 0.92, 0.85],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.92,
        reference_text="Reference",
        target_key="trace.last.outputs.response",
    )

    roundtrip_check = serialization_roundtrip(check)

    interaction = Interaction(inputs={}, outputs={"response": "Answer"})
    result = await roundtrip_check.run(Trace(interactions=[interaction]))

    assert result.status == CheckStatus.PASS
    assert result.details["threshold"] == 0.92


async def test_default_threshold() -> None:
    """Test that default threshold is 0.95."""
    embedding_model = MockEmbeddingModel(embeddings={})
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        reference_text="test",
    )
    assert check.threshold == 0.95


async def test_missing_reference_text_in_trace() -> None:
    """Test behavior when reference text is not found in trace."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.0, 0.0],
            "None": [0.0, 1.0, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={},
        outputs={"response": "Answer"},
        # No reference_text in metadata
    )
    result = await check.run(Trace(interactions=[interaction]))

    # When reference is not found, check fails early
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for reference text key 'trace.last.metadata.reference_text'."
        in result.message
    )
    assert isinstance(result.details["reference_text"], NoMatch)
    assert "reference_text_key" in result.details


async def test_missing_actual_answer_in_trace() -> None:
    """Test behavior when actual answer field is not found in trace."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "None": [1.0, 0.0, 0.0],
            "Reference": [0.9, 0.1, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        reference_text="Reference",
        target_key="trace.last.outputs.nonexistent_field",
    )
    interaction = Interaction(
        inputs={},
        outputs={"response": "Some answer"},
        # actual_answer_key points to nonexistent field
    )
    result = await check.run(Trace(interactions=[interaction]))

    # When answer field is not found, check fails early
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for actual answer key 'trace.last.outputs.nonexistent_field'."
        in result.message
    )
    assert isinstance(result.details["actual_answer"], NoMatch)
    # ``details`` names the canonical field, not the ``actual_answer_key`` alias.
    assert "target_key" in result.details


async def test_both_reference_and_answer_missing() -> None:
    """Test behavior when both reference and answer are not found."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "None": [1.0, 0.0, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        target_key="trace.last.outputs.missing",
        reference_text_key="trace.last.metadata.missing",
    )
    interaction = Interaction(
        inputs={},
        outputs={"response": "Answer"},
        metadata={"other": "data"},
    )
    result = await check.run(Trace(interactions=[interaction]))

    # Check fails when reference text is missing (checked first)
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for reference text key 'trace.last.metadata.missing'."
        in result.message
    )
    assert isinstance(result.details["reference_text"], NoMatch)


async def test_empty_trace_with_no_direct_reference() -> None:
    """Test behavior with empty trace and no direct reference text."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "None": [1.0, 0.0, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
    )
    result = await check.run(Trace())

    # Check fails when reference text is missing
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for reference text key 'trace.last.metadata.reference_text'."
        in result.message
    )
    assert isinstance(result.details["reference_text"], NoMatch)


async def test_missing_outputs_field_in_interaction() -> None:
    """Test behavior when interaction has empty outputs."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "None": [1.0, 0.0, 0.0],
            "Reference": [0.9, 0.1, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        reference_text="Reference",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(
        inputs={"query": "test"},
        outputs={},  # Empty outputs, no response field
    )
    result = await check.run(Trace(interactions=[interaction]))

    # When response field doesn't exist in outputs, check fails
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for actual answer key 'trace.last.outputs.response'."
        in result.message
    )
    assert isinstance(result.details["actual_answer"], NoMatch)


async def test_missing_metadata_in_interaction() -> None:
    """Test behavior when interaction has no metadata."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.0, 0.0],
            "None": [0.9, 0.1, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        target_key="trace.last.outputs.response",
        reference_text_key="trace.last.metadata.reference",
    )
    interaction = Interaction(
        inputs={},
        outputs={"response": "Answer"},
        # No metadata field
    )
    result = await check.run(Trace(interactions=[interaction]))

    # When metadata doesn't exist, check fails (reference not found)
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for reference text key 'trace.last.metadata.reference'."
        in result.message
    )
    assert isinstance(result.details["reference_text"], NoMatch)


async def test_invalid_jsonpath_key() -> None:
    """Test behavior with an invalid JSONPath expression."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Answer": [1.0, 0.0, 0.0],
            "None": [0.9, 0.1, 0.0],
        }
    )
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=0.85,
        target_key="trace.last.outputs.response",
        reference_text_key="trace.nonexistent.deeply.nested.field",
    )
    interaction = Interaction(
        inputs={},
        outputs={"response": "Answer"},
    )
    result = await check.run(Trace(interactions=[interaction]))

    # Invalid path resolves to NoMatch, causing check to error
    assert result.status == CheckStatus.ERROR
    assert result.message is not None
    assert (
        "No value found for reference text key 'trace.nonexistent.deeply.nested.field'."
        in result.message
    )
    assert isinstance(result.details["reference_text"], NoMatch)


async def test_similarity_at_exact_threshold() -> None:
    """Test behavior when similarity equals threshold exactly."""
    embedding_model = MockEmbeddingModel(
        embeddings={
            "Text A": [1.0, 0.0, 0.0],
            "Text B": [1.0, 0.0, 0.0],
        }
    )
    # Identical vectors have similarity 1.0
    check = SemanticSimilarity(
        embedding_model=embedding_model,
        threshold=1.0,
        reference_text="Text B",
        target_key="trace.last.outputs.response",
    )
    interaction = Interaction(inputs={}, outputs={"response": "Text A"})
    result = await check.run(Trace(interactions=[interaction]))

    # Should pass when similarity >= threshold
    assert result.status == CheckStatus.PASS
    assert result.details["similarity"] == 1.0


@pytest.mark.asyncio
async def test_list_valued_key_is_rejected_instead_of_embedding_its_repr():
    """A key resolving to several values must not be embedded as `str(list)`.

    Without this guard the check embeds "['a', 'b']" -- brackets and quotes
    included -- and reports an ordinary pass/fail on a score computed from
    text no one wrote.
    """
    embedded: list[list[str]] = []
    trace = Trace[str, str](
        interactions=[
            Interaction(inputs="q1", outputs="a1", metadata={"ref": "first"}),
            Interaction(inputs="q2", outputs="a2", metadata={"ref": "second"}),
        ]
    )
    check = SemanticSimilarity(
        target_key="trace.last.outputs",
        reference_text_key="trace.interactions[*].metadata.ref",
        threshold=0.5,
        embedding_model=_recording_embedding_model(embedded),
    )

    result = await check.run(trace)

    assert result.errored
    assert "must be a single value" in (result.message or "")
    assert "reference text" in (result.message or "")
    assert "list" in (result.message or "")
    assert embedded == [], "nothing should have been sent to the embedding model"


@pytest.mark.asyncio
async def test_dict_valued_actual_answer_key_is_rejected():
    """Dict outputs must produce an error before embedding the actual answer.

    The list-valued reference test only exercises the reference guard.
    `trace.last.outputs` often resolves to a dict; that path must reject
    before embedding too.
    """
    embedded: list[list[str]] = []
    trace = Trace[str, dict[str, str]](
        interactions=[
            Interaction(
                inputs="q",
                outputs={"response": "Paris"},
                metadata={"ref": "Paris"},
            )
        ]
    )
    check = SemanticSimilarity(
        target_key="trace.last.outputs",
        reference_text_key="trace.last.metadata.ref",
        threshold=0.5,
        embedding_model=_recording_embedding_model(embedded),
    )

    result = await check.run(trace)

    assert result.errored
    assert "must be a single value" in (result.message or "")
    assert "actual answer" in (result.message or "")
    assert "dict" in (result.message or "")
    assert embedded == [], "nothing should have been sent to the embedding model"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label, key",
    [
        ("actual answer", "trace.last.outputs"),
        ("reference text", "trace.last.metadata.ref"),
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"answer": "Paris"}, id="dict"),
        pytest.param(["Paris"], id="list"),
        pytest.param(("Paris",), id="tuple"),
        pytest.param({"Paris"}, id="set"),
    ],
)
async def test_collection_inputs_remain_errors_under_not(
    label: str, key: str, value: object
) -> None:
    """Neither input can yield a verdict when it contains a collection."""
    embedded: list[list[str]] = []
    trace = Trace[str, object](
        interactions=[
            Interaction(
                inputs="q",
                outputs=value if label == "actual answer" else "Paris",
                metadata={"ref": value if label == "reference text" else "Paris"},
            )
        ]
    )
    check = SemanticSimilarity(
        target_key="trace.last.outputs",
        reference_text_key="trace.last.metadata.ref",
        threshold=0.5,
        embedding_model=_recording_embedding_model(embedded),
    )

    inner = await check.run(trace)
    outer = await Not(check=check).run(trace)

    assert inner.errored
    assert outer.errored
    assert not outer.passed
    assert inner.message == (
        f"Value for {label} key '{key}' must be a single value, but "
        f"found {type(value).__name__}. Use a key that resolves to one value."
    )
    assert outer.message == inner.message
    assert inner.details == {
        "reference_text_key": check.reference_text_key,
        "target_key": check.target_key,
        "value": str(value),
    }
    assert outer.details == inner.details
    assert embedded == []


@pytest.mark.asyncio
async def test_scalar_key_still_stringifies():
    """Non-string scalars keep working; only collections are rejected."""
    embedded: list[list[str]] = []
    trace = Trace[str, str](
        interactions=[Interaction(inputs="q", outputs="42", metadata={"ref": 42})]
    )
    check = SemanticSimilarity(
        target_key="trace.last.outputs",
        reference_text_key="trace.last.metadata.ref",
        threshold=0.5,
        embedding_model=_recording_embedding_model(embedded),
    )

    result = await check.run(trace)

    assert result.passed
    assert embedded == [["42", "42"]]
