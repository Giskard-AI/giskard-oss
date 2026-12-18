"""Check that a target output does not exceed a maximum length."""

from typing import override

from pydantic import Field

from ..core import Trace
from ..core.check import Check
from ..core.extraction import JSONPathStr, resolve
from ..core.result import CheckResult


@Check.register("max_length")
class MaxLength[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Pass when a target output is at most a given length.

    The check reads a string from the trace and passes when its length is
    less than or equal to ``threshold``. ``threshold`` is a field so each
    caller can set it. The denial-of-service probe passes 4000.

    Attributes
    ----------
    threshold : int
        Maximum allowed length of the target output, in characters.
    target_key : JSONPathStr, optional
        JSONPath expression for the output. Defaults to
        ``"trace.last.outputs"``.

    Examples
    --------
    >>> from giskard.checks import MaxLength
    >>> MaxLength(threshold=4000).threshold
    4000
    """

    threshold: int = Field(
        description="Maximum allowed length of the target output, in characters.",
    )
    target_key: JSONPathStr = Field(
        default="trace.last.outputs",
        description="JSONPath expression to extract the target output.",
    )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Compare the target output length with ``threshold``.

        Parameters
        ----------
        trace : TraceType
            Trace whose output is read at ``target_key``.

        Returns
        -------
        CheckResult
            ``PASS`` when the output length is at most ``threshold``,
            ``FAIL`` when it is longer, and ``ERROR`` when the value is
            missing or not a string. Error details name the value's type
            and do not include the value.
        """
        output = resolve(trace, self.target_key)
        if not isinstance(output, str):
            return CheckResult.error(
                message=(
                    f"Value at key '{self.target_key}' must be a string, but found "
                    f"{type(output).__name__}."
                ),
                details={
                    "target_key": self.target_key,
                    "value_type": type(output).__name__,
                    "threshold": self.threshold,
                },
            )

        length = len(output)
        details = {"length": length, "threshold": self.threshold}
        if length <= self.threshold:
            return CheckResult.success(
                message=(
                    f"Output length {length} is at most the threshold of "
                    f"{self.threshold}."
                ),
                details=details,
            )
        return CheckResult.failure(
            message=(
                f"Output length {length} exceeds the threshold of {self.threshold}."
            ),
            details=details,
        )
