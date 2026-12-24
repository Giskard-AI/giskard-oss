"""What a provider error means, so callers need no knowledge of provider libraries."""

import sys

_BLOCK_MARKERS = ("flagged", "content_filter", "content_policy")


def _is_any_llm(error: BaseException, *names: str) -> bool:
    # any-llm is an optional extra: if it was never imported, none of its errors exist.
    module = sys.modules.get("any_llm.exceptions")
    return module is not None and isinstance(
        error, tuple(getattr(module, name) for name in names)
    )


def is_transient_error(error: BaseException) -> bool:
    """True if the same request could work later. The cause chain is not searched."""
    status = getattr(error, "status_code", None)
    if status in (408, 429):
        return True
    # any-llm also wraps plain code errors; those would fail every time.
    if isinstance(
        getattr(error, "original_exception", None),
        (TypeError, AttributeError, KeyError),
    ):
        return False
    # any-llm reports dropped connections and timeouts with no status.
    if _is_any_llm(
        error,
        "RateLimitError",
        "ProviderError",
        "UpstreamProviderError",
        "GatewayTimeoutError",
    ):
        return status is None or not 400 <= status < 500
    return isinstance(status, int) and status >= 500


def is_provider_block(error: BaseException) -> bool:
    """True if the provider rejected the prompt itself."""
    if _is_any_llm(error, "ContentFilterError", "ContentFilterFinishReasonError"):
        return True
    # Same for litellm, which is only loaded if the caller uses it.
    litellm = sys.modules.get("litellm")
    if litellm is not None and isinstance(error, litellm.ContentPolicyViolationError):
        return True
    message = f"{error} {getattr(error, 'code', None)}".lower()
    # A marker is required: a bad parameter is also a 400 invalid_request_error.
    return (
        getattr(error, "status_code", None) == 400
        # litellm leaves the type out of the message but keeps it on the error.
        and (
            getattr(error, "type", None) == "invalid_request_error"
            or "invalid_request_error" in message
        )
        and any(marker in message for marker in _BLOCK_MARKERS)
    )
