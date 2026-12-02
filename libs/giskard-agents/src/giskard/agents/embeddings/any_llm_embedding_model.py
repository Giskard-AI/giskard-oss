"""Opt-in any-llm backed embedding model (phase 1).

Install the optional dependency with ``pip install giskard-agents[any-llm]``.
Importing this module is safe without any-llm; instantiation raises ImportError.
"""

from typing import Any

import numpy as np
import tenacity as t
from pydantic import Field, PrivateAttr

from ..generators._any_llm_models import LoopClients, import_any_llm, should_retry
from ..generators.middleware import RetryPolicy
from .base import BaseEmbeddingModel, EmbeddingParams


@BaseEmbeddingModel.register("any_llm")
class AnyLLMEmbeddingModel(BaseEmbeddingModel):
    """An embedding model backed by any-llm.

    Provider errors (including a rejected ``dimensions``) propagate as any-llm's
    own exceptions with the provider's message intact.
    """

    model: str = Field(
        default="gemini/gemini-embedding-001",
        description="'provider/model'; legacy 'google/', 'azure/' and 'azure_ai/' "
        "prefixes are aliased like the generator.",
    )
    api_base: str | None = Field(
        default=None, description="Override the provider base URL."
    )
    api_version: str | None = Field(
        default=None,
        description="Azure only: dated versions are ignored with a warning; "
        "'preview' selects the preview query value.",
    )
    retry_policy: RetryPolicy | None = Field(default_factory=RetryPolicy)
    _clients: LoopClients = PrivateAttr(default_factory=LoopClients)

    def model_post_init(self, __context: Any) -> None:
        """Fail fast if any-llm is not installed."""
        super().model_post_init(__context)
        import_any_llm()

    async def _embed(
        self, texts: list[str], params: EmbeddingParams | None = None
    ) -> list[np.ndarray]:
        params_ = self.params.model_dump()
        if params is not None:
            params_.update(params.model_dump(exclude_unset=True))

        client, model = self._clients.get(self.model, self.api_base, self.api_version)
        policy = self.retry_policy or RetryPolicy(max_attempts=1)
        retrier = policy.retrying(
            t.retry_if_exception(lambda e: isinstance(e, Exception) and should_retry(e))
        )
        response = await retrier(
            client.aembedding, model=model, inputs=texts, **params_
        )
        return [np.array(elt.embedding) for elt in response.data]
