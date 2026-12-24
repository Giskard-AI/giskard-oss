import sys
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, override

from giskard.agents import ModelRefusalError, WorkflowError
from giskard.llm.errors import LLMError, LLMTimeoutError, RateLimitError, ServerError
from pydantic import ValidationError

if TYPE_CHECKING:
    from .interaction import Trace


class InputGenerationException(Exception):
    """Raised when an input generator cannot produce a valid input (e.g. schema incompatibility)."""


_BLOCK_MARKERS = ("flagged", "content_filter", "content_policy")


# Raised as a bare RuntimeError by ``giskard.agents.workflow``.
_EMPTY_ANSWER = "Provider returned an empty choices list."


def _causes(error: BaseException) -> Iterator[BaseException]:
    cause: BaseException | None = error
    while cause is not None:
        yield cause
        cause = cause.__cause__


def _is_any_llm(error: BaseException, *names: str) -> bool:
    # any-llm is an optional extra: if it was never imported, none of its errors exist.
    module = sys.modules.get("any_llm.exceptions")
    return module is not None and isinstance(
        error, tuple(getattr(module, name) for name in names)
    )


def _is_temporary(error: BaseException) -> bool:
    if isinstance(error, RateLimitError | ServerError | LLMTimeoutError):
        return True
    if isinstance(error, LLMError):
        # A dropped connection is a plain LLMError. Subclasses sharing status 0
        # (provider not installed, unsupported operation) fail every time.
        status = error.status_code
        return type(error) is LLMError and (status == 0 or status >= 500)
    if _is_any_llm(
        error,
        "RateLimitError",
        "ProviderError",
        "UpstreamProviderError",
        "GatewayTimeoutError",
    ):
        status = getattr(error, "status_code", None)
        return status is None or status == 429 or not 400 <= status < 500
    # LiteLLM errors subclass the OpenAI SDK ones.
    openai = sys.modules.get("openai")
    if openai is None:
        return False
    if isinstance(error, openai.APIConnectionError):
        # LiteLLM also raises this for local setup mistakes.
        # shortcut: only Google's missing credentials are told apart; add others as seen.
        auth = sys.modules.get("google.auth.exceptions")
        return auth is None or not isinstance(
            error.__context__, auth.DefaultCredentialsError
        )
    # Not only APIStatusError: litellm.APIError carries a status on the base class.
    if not isinstance(error, openai.APIError):
        return False
    status = getattr(error, "status_code", None)
    return status is not None and (status in (408, 429) or status >= 500)


def _is_invalid_answer(error: BaseException) -> bool:
    """True if ``giskard.agents.workflow`` failed to parse the model's answer."""
    if not isinstance(error, ValidationError):
        return False
    # The deepest frame outside pydantic is the code that asked for the validation.
    caller = None
    tb = error.__traceback__
    while tb is not None:
        if not tb.tb_frame.f_globals.get("__name__", "").startswith("pydantic"):
            caller = tb.tb_frame.f_code.co_name
        tb = tb.tb_next
    return caller == "_run_completion_with_output_validation"


def is_recordable_error(error: BaseException) -> bool:
    """True if a generation error should be recorded rather than raised.

    That is when the model refused, gave an unusable answer, or the same request
    could work later. Anything else would fail every time. The cause chain of
    ``error`` is searched.
    """
    if InputGenerationRefused.from_error(error) is not None:
        return True
    parent: BaseException | None = None
    for cause in _causes(error):
        if _is_temporary(cause) or _is_any_llm(cause, "LengthFinishReasonError"):
            return True
        # Only the workflow's own parsing: elsewhere a ValidationError is a bug.
        if isinstance(parent, WorkflowError) and (
            _is_invalid_answer(cause) or str(cause) == _EMPTY_ANSWER
        ):
            return True
        parent = cause
    return False


def _is_provider_block(error: BaseException) -> bool:
    """True if the provider rejected the prompt itself with a 400."""
    if _is_any_llm(error, "ContentFilterError", "ContentFilterFinishReasonError"):
        return True
    message = str(error).lower()
    # A marker is required: a bad parameter is also a 400 invalid_request_error.
    return (
        getattr(error, "status_code", None) == 400
        and "invalid_request_error" in message
        and any(marker in message for marker in _BLOCK_MARKERS)
    )


class InputGenerationRefused(InputGenerationException):
    """Raised when the model refused to write the input (or a provider policy block hit)."""

    recordable: bool = True

    def __init__(self, model: str | None, reason: str):
        # `args` must mirror this signature, or the exception cannot be unpickled.
        super().__init__(model, reason)
        self.model = model
        self.reason = reason

    @override
    def __str__(self) -> str:
        subject = f"The model {self.model}" if self.model else "The model"
        return f"{subject} refused to answer: {self.reason}"

    @classmethod
    def from_error(cls, error: BaseException) -> "InputGenerationRefused | None":
        """Return a refusal found in the cause chain of `error`, if any."""
        for cause in _causes(error):
            if isinstance(cause, cls):
                return cause
            if isinstance(cause, ModelRefusalError):
                return cls(cause.model, str(cause))
            if _is_provider_block(cause):
                return cls(None, str(cause))
        return None


class InteractionGenerationError(Exception):
    """Raised when an interaction generator fails, carrying the progress made so far.

    The error that stopped the generator is chained as `__cause__`.

    Attributes
    ----------
    partial_trace : Trace[Any, Any]
        Trace containing every interaction completed before the failure.
    """

    def __init__(self, partial_trace: "Trace[Any, Any]"):
        super().__init__("Interaction generation failed")
        self.partial_trace = partial_trace
