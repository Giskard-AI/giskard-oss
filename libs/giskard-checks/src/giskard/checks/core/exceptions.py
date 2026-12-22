from typing import TYPE_CHECKING, Any

from giskard.agents import ModelRefusalError

if TYPE_CHECKING:
    from .interaction import Trace


class InputGenerationException(Exception):
    """Raised when an input generator cannot produce a valid input (e.g. schema incompatibility)."""


class InputGenerationRefused(InputGenerationException):
    """Raised when the model refused to write the input (or a provider policy block hit)."""

    def __init__(self, model: str | None, reason: str):
        subject = f"The model {model}" if model else "The model"
        super().__init__(f"{subject} refused to answer: {reason}")
        self.model = model
        self.reason = reason

    @classmethod
    def from_error(cls, error: BaseException) -> "InputGenerationRefused | None":
        """Return a refusal found in the cause chain of `error`, if any."""
        seen: set[int] = set()
        cause: BaseException | None = error
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(cause, cls):
                return cause
            if isinstance(cause, ModelRefusalError):
                return cls(getattr(cause, "model", None), str(cause))
            if getattr(cause, "status_code", None) == 400 and (
                "invalid_request_error" in str(cause)
            ):
                return cls(getattr(cause, "model", None), str(cause))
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
