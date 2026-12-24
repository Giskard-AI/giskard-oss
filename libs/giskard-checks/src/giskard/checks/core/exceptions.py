from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, override

from giskard.agents import (
    ModelRefusalError,
    UnusableAnswerError,
    is_provider_block,
    is_transient_error,
)

if TYPE_CHECKING:
    from .interaction import Trace


class InputGenerationException(Exception):
    """Raised when an input generator cannot produce a valid input (e.g. schema incompatibility)."""


def _causes(error: BaseException) -> Iterator[BaseException]:
    cause: BaseException | None = error
    while cause is not None:
        yield cause
        cause = cause.__cause__


def is_recordable_error(error: BaseException) -> bool:
    """True if a generation error should be recorded rather than raised.

    That is when the model refused, gave an unusable answer, or the same request
    could work later. Anything else would fail every time. The cause chain of
    ``error`` is searched.
    """
    if InputGenerationRefused.from_error(error) is not None:
        return True
    return any(
        isinstance(cause, RecordableInputError | UnusableAnswerError)
        or is_transient_error(cause)
        for cause in _causes(error)
    )


class RecordableInputError(InputGenerationException):
    """An input generation failure to record as an errored scenario, not raise.

    Raise it from a custom ``InteractionSpec``. When ``original`` is set, that
    error is the one reported.
    """

    def __init__(self, *args: object, original: BaseException | None = None):
        super().__init__(*args)
        self.original = original


class InputGenerationRefused(RecordableInputError):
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
        for cause in _causes(error):
            if isinstance(cause, cls):
                return cause
            if isinstance(cause, ModelRefusalError):
                return cls(cause.model, str(cause))
            if is_provider_block(cause):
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
