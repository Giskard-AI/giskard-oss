"""Model-string aliasing and Azure client options for any-llm (reusable, no giskard deps)."""

import logging
import os
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# Legacy giskard-llm provider prefixes -> any-llm provider names.
PROVIDER_ALIASES = {
    "google": "gemini",
    "azure": "azureopenai",
    "azure_ai": "azureopenai",
}

# Legacy env vars per prefix: (api key, endpoint, api version).
_AZURE_ENV = {
    "azure": ("AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION"),
    "azure_ai": ("AZURE_AI_API_KEY", "AZURE_AI_ENDPOINT", "AZURE_AI_API_VERSION"),
}


def split_model(model: str) -> tuple[str, str]:
    """Split ``provider/model`` into any-llm ``(provider, model)``, aliasing legacy names."""
    from any_llm import AnyLLM

    prefix, _, name = model.partition("/")
    provider = PROVIDER_ALIASES.get(prefix, prefix)
    supported = AnyLLM.get_supported_providers()
    if not name or provider not in supported:
        raise ValueError(
            f"Cannot route model {model!r}: expected '<provider>/<model>' with a "
            f"supported provider. Supported: {', '.join(sorted({*supported, *PROVIDER_ALIASES}))}."
        )
    return provider, name


def _v1_endpoint(api_base: str) -> str:
    """Foundry/Azure hosts: keep scheme+host; any-llm appends ``/openai/v1``."""
    parts = urlsplit(api_base)
    if (parts.hostname or "").endswith(".azure.com"):
        return f"{parts.scheme}://{parts.netloc}"
    return api_base


def client_kwargs(
    model: str, api_base: str | None, api_version: str | None
) -> dict[str, Any]:
    """Keyword arguments for ``AnyLLM.create`` (beyond the provider name)."""
    env = _AZURE_ENV.get(model.partition("/")[0])
    if env is None:
        return {"api_base": api_base}
    key_var, base_var, version_var = env
    kwargs: dict[str, Any] = {}
    if api_key := os.environ.get(key_var):
        kwargs["api_key"] = api_key
    api_base = api_base or os.environ.get(base_var)
    kwargs["api_base"] = _v1_endpoint(api_base) if api_base else None
    version = api_version or os.environ.get(version_var)
    if version == "preview":
        kwargs["default_query"] = {"api-version": "preview"}
    elif version not in (None, "", "v1"):
        logger.warning(
            "Ignoring Azure api_version %r: any-llm uses the /openai/v1/ routes and "
            "rejects dated versions. Set api_version='preview' to request the preview "
            "query value.",
            version,
        )
    return kwargs
