from .any_llm_embedding_model import AnyLLMEmbeddingModel
from .base import BaseEmbeddingModel
from .litellm_embedding_model import LitellmEmbeddingModel

# Default embedding model uses Litellm
EmbeddingModel = LitellmEmbeddingModel

__all__ = [
    "AnyLLMEmbeddingModel",
    "BaseEmbeddingModel",
    "LitellmEmbeddingModel",
    "EmbeddingModel",
]
