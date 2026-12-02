"""Model-string aliasing and Azure client options for any-llm (reusable, no giskard deps)."""

import asyncio
import logging
import os
import weakref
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


def import_any_llm() -> Any:
    """Import any-llm lazily with an actionable error when the extra is missing."""
    try:
        import any_llm

        return any_llm
    except ImportError as exc:
        raise ImportError(
            "any-llm backends require the optional 'any-llm' dependency. "
            "Install it with: pip install giskard-agents[any-llm]"
        ) from exc


def should_retry(err: Exception) -> bool:
    """Retry rate limits, timeouts and 5xx; never auth or invalid-request errors."""
    import_any_llm()
    from any_llm import ProviderError, RateLimitError
    from any_llm.exceptions import GatewayTimeoutError, UpstreamProviderError

    if isinstance(err, RateLimitError | GatewayTimeoutError):
        return True
    # status_code None means a timeout or connection error (see any_llm.exceptions).
    status = getattr(err, "status_code", None)
    return isinstance(err, ProviderError | UpstreamProviderError) and (
        status is None or status >= 500
    )


def create_client(model: str, api_base: str | None, api_version: str | None) -> Any:
    """Build the any-llm client for ``model``; returns ``(client, bare_model_name)``."""
    provider, name = split_model(model)
    # unified_exceptions: raise any-llm's own exceptions, not the SDK's.
    client = import_any_llm().AnyLLM.create(
        provider,
        unified_exceptions=True,
        max_retries=0,  # RetryPolicy is the only retry layer; SDK retries would multiply it
        **client_kwargs(model, api_base, api_version),
    )
    return client, name


class LoopClients:
    """Caches one any-llm client per running event loop.

    A client's connection pool is bound to the loop it first ran on, so a
    generator used from several loops (tests, worker-thread bridges) must not
    share one. Entries die with their loop.
    """

    def __init__(self) -> None:
        self._by_loop: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, tuple[tuple[Any, ...], Any]
        ] = weakref.WeakKeyDictionary()

    def __deepcopy__(self, memo: dict[int, Any]) -> "LoopClients":
        return LoopClients()  # loops and live clients cannot be copied

    def get(self, model: str, api_base: str | None, api_version: str | None) -> Any:
        """Return ``(client, bare_model_name)``, rebuilt if the settings changed."""
        key = (model, api_base, api_version)
        loop = asyncio.get_running_loop()
        cached = self._by_loop.get(loop)
        if cached is None or cached[0] != key:
            cached = self._by_loop[loop] = (key, create_client(*key))
        return cached[1]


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
    prefix = model.partition("/")[0]
    env = _AZURE_ENV.get(prefix)
    if env is None and prefix != "azureopenai":
        return {"api_base": api_base}
    kwargs: dict[str, Any] = {}
    if env is None:  # native azureopenai: any-llm reads its own env; only map version
        return {"api_base": api_base, **_version_kwargs(api_version)}
    key_var, base_var, version_var = env
    if api_key := os.environ.get(key_var):
        kwargs["api_key"] = api_key
    api_base = api_base or os.environ.get(base_var)
    kwargs["api_base"] = _v1_endpoint(api_base) if api_base else None
    return {**kwargs, **_version_kwargs(api_version or os.environ.get(version_var))}


def _version_kwargs(version: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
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
