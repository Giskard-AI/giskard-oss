from typing import TYPE_CHECKING, Any, override

from giskard.agents import ModelRefusalError

if TYPE_CHECKING:
    from .interaction import Trace


class InputGenerationException(Exception):
    """Raised when an input generator cannot produce a valid input (e.g. schema incompatibility)."""


_BLOCK_MARKERS = ("flagged", "content_filter", "content_policy")


def _is_provider_block(error: BaseException) -> bool:
    """True if the provider rejected the prompt itself with a 400."""
    message = str(error).lower()
    # A marker is required: a bad parameter is also a 400 invalid_request_error.
    return (
        getattr(error, "status_code", None) == 400
        and "invalid_request_error" in message
        and any(marker in message for marker in _BLOCK_MARKERS)
    )


class InputGenerationRefused(InputGenerationException):
    """Raised when the model refused to write the input (or a provider policy block hit)."""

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
        cause: BaseException | None = error
        while cause is not None:
            if isinstance(cause, cls):
                return cause
            if isinstance(cause, ModelRefusalError):
                return cls(cause.model, str(cause))
            if _is_provider_block(cause):
                return cls(None, str(cause))
            cause = cause.__cause__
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
