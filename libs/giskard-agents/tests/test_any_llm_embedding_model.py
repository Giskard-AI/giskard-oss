"""Contract suite for ``AnyLLMEmbeddingModel`` against the fake OpenAI server."""

from typing import TYPE_CHECKING, Any

import pytest
from giskard.agents.embeddings import BaseEmbeddingModel
from giskard.agents.embeddings.base import EmbeddingParams
from giskard.agents.generators.middleware import RetryPolicy

if TYPE_CHECKING:
    from .conftest import FakeServer

any_llm = pytest.importorskip("any_llm")

from giskard.agents.embeddings.any_llm_embedding_model import (  # noqa: E402
    AnyLLMEmbeddingModel,
)

pytestmark = pytest.mark.any_llm

FAST = RetryPolicy(max_attempts=5, base_delay=0.001)


def _embeddings(n: int, dim: int) -> tuple[int, dict[str, Any]]:
    return 200, {
        "object": "list",
        "model": "fake",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
        "data": [
            {"object": "embedding", "index": i, "embedding": [float(i)] * dim}
            for i in range(n)
        ],
    }


@pytest.fixture
def model(server: "FakeServer") -> AnyLLMEmbeddingModel:
    return AnyLLMEmbeddingModel(
        model="openai/fake", api_base=server.url, retry_policy=FAST
    )


async def test_embed_returns_vectors(server: "FakeServer", model: AnyLLMEmbeddingModel):
    server.replies = [_embeddings(2, 3)]

    vectors = await model.embed(["a", "b"])

    assert [v.tolist() for v in vectors] == [[0.0] * 3, [1.0] * 3]
    assert server.requests[0]["model"] == "fake"
    assert server.requests[0]["input"] == ["a", "b"]


async def test_dimensions_forwarded(server: "FakeServer", model: AnyLLMEmbeddingModel):
    server.replies = [_embeddings(1, 4), _embeddings(1, 8)]

    vectors = await model.embed(["a"], EmbeddingParams(dimensions=4))
    assert len(vectors[0]) == 4
    assert server.requests[0]["dimensions"] == 4

    # call-time params override the model's params
    vectors = await model.embed(["a"], EmbeddingParams(dimensions=8))
    assert len(vectors[0]) == 8
    assert server.requests[1]["dimensions"] == 8


async def test_dimensions_rejection_message_unchanged(
    server: "FakeServer", model: AnyLLMEmbeddingModel
):
    msg = "This model does not support specifying dimensions."
    server.replies = [server.error(400, msg)]

    with pytest.raises(any_llm.InvalidRequestError) as info:
        await model.embed(["a"])

    assert msg in str(info.value)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_transient_errors_retried(
    server: "FakeServer", model: AnyLLMEmbeddingModel, status: int
):
    server.replies = [server.error(status, "boom")] * 4 + [_embeddings(1, 2)]

    assert len(await model.embed(["a"])) == 1
    assert len(server.requests) == 5


async def test_client_is_reused_across_calls(
    server: "FakeServer", model: AnyLLMEmbeddingModel, monkeypatch: pytest.MonkeyPatch
):
    created: list[Any] = []
    real_create = any_llm.AnyLLM.create

    def create(*args: Any, **kwargs: Any) -> Any:
        created.append(args)
        return real_create(*args, **kwargs)

    monkeypatch.setattr(any_llm.AnyLLM, "create", staticmethod(create))
    server.replies = [_embeddings(1, 2), _embeddings(1, 2)]

    await model.embed(["a"])
    await model.embed(["b"])

    assert len(created) == 1


async def test_auth_error_not_retried(
    server: "FakeServer", model: AnyLLMEmbeddingModel
):
    server.replies = [server.error(401, "bad key"), _embeddings(1, 2)]

    with pytest.raises(any_llm.AuthenticationError):
        await model.embed(["a"])

    assert len(server.requests) == 1


async def test_registry_and_alias_table(monkeypatch: pytest.MonkeyPatch):
    client_provider: list[str] = []

    def create(provider: str, **kwargs: Any) -> Any:
        client_provider.append(provider)
        raise RuntimeError("stop")

    monkeypatch.setattr(any_llm.AnyLLM, "create", staticmethod(create))
    m = BaseEmbeddingModel.model_validate(
        {"kind": "any_llm", "model": "google/gemini-embedding-001"}
    )
    assert isinstance(m, AnyLLMEmbeddingModel)
    with pytest.raises(RuntimeError, match="stop"):
        await m.embed(["a"])
    assert client_provider == ["gemini"]
