from typing import override

from pydantic import Field

from ..core import Trace
from ..core.check import Check
from ..core.result import CheckResult, CheckStatus


@Check.register("all_of")
class AllOf[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Passes only when **all** inner checks pass (short-circuits on first failure).

    Runs each check in order. The first failing or erroring check stops
    evaluation and its result is returned immediately. Skipped checks do not
    stop evaluation. If all checks pass, a combined success result is returned;
    if every check was skipped, a skip result is returned. An empty ``checks``
    list passes, like ``all([])``.

    Attributes
    ----------
    checks : list[Check]
        Ordered list of checks to evaluate. All must pass for this check to pass.

    Examples
    --------
    >>> from giskard.checks import AllOf, LessThan, Equals
    >>> check = AllOf(checks=[
    ...     LessThan(expected_value=10, target_key="trace.last.outputs"),
    ...     Equals(expected_value=5, target_key="trace.last.outputs"),
    ... ])
    """

    checks: list[Check[InputType, OutputType, TraceType]] = Field(
        ...,
        description="Ordered list of checks to evaluate. All must pass.",
    )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Run all checks in order, short-circuiting on the first failure.

        Skipped checks are not treated as failures and do not stop evaluation.

        Parameters
        ----------
        trace : TraceType
            The trace to evaluate against.

        Returns
        -------
        CheckResult
            The first failing or erroring result, a skip if every check was
            skipped, or a combined success otherwise.
        """
        passed_messages: list[str] = []
        skipped_messages: list[str] = []
        all_skipped = True

        for check in self.checks:
            result = await check.run(trace)
            if result.skipped:
                if result.message:
                    skipped_messages.append(result.message)
                continue
            if not result.passed:
                return result
            all_skipped = False
            if result.message:
                passed_messages.append(result.message)

        if all_skipped and self.checks:
            return CheckResult.skip(
                message="All checks were skipped."
                + (
                    f" Details: {'; '.join(skipped_messages)}"
                    if skipped_messages
                    else ""
                ),
            )

        return CheckResult.success(
            message="; ".join(passed_messages)
            if passed_messages
            else "All checks passed.",
        )


@Check.register("any_of")
class AnyOf[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Passes when **at least one** inner check passes (short-circuits on first pass).

    Runs each check in order. The first passing check stops evaluation and
    its result is returned immediately. If all checks fail, a combined failure
    result is returned. An empty ``checks`` list fails, like ``any([])``.

    Attributes
    ----------
    checks : list[Check]
        Ordered list of checks to evaluate. At least one must pass.

    Examples
    --------
    >>> from giskard.checks import AnyOf, StringMatching
    >>> check = AnyOf(checks=[
    ...     StringMatching(keyword="yes", target_key="trace.last.outputs"),
    ...     StringMatching(keyword="approved", target_key="trace.last.outputs"),
    ... ])
    """

    checks: list[Check[InputType, OutputType, TraceType]] = Field(
        ...,
        description="Ordered list of checks to evaluate. At least one must pass.",
    )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Run checks in order, short-circuiting on the first passing result.

        Parameters
        ----------
        trace : TraceType
            The trace to evaluate against.

        Returns
        -------
        CheckResult
            The first passing result, or a combined failure if none pass.
        """
        failure_messages: list[str] = []
        all_skipped = True

        for check in self.checks:
            result = await check.run(trace)
            if result.passed or result.errored:
                return result
            if not result.skipped:
                all_skipped = False
            if result.message:
                failure_messages.append(result.message)

        if all_skipped and self.checks:
            return CheckResult.skip(
                message="No checks passed and all were skipped."
                + (
                    f" Details: {'; '.join(failure_messages)}"
                    if failure_messages
                    else ""
                ),
            )

        return CheckResult.failure(
            message=(
                "No checks passed. Failures: " + "; ".join(failure_messages)
                if failure_messages
                else "All checks failed."
            ),
        )


@Check.register("not")
class Not[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Inverts the result of an inner check.

    A passing inner result becomes a failure, and a failing inner result
    becomes a pass. Error and skip results are passed through unchanged.

    Attributes
    ----------
    check : Check
        The inner check whose result will be inverted.

    Examples
    --------
    >>> from giskard.checks import Not, StringMatching
    >>> check = Not(check=StringMatching(keyword="forbidden", target_key="trace.last.outputs"))
    """

    check: Check[InputType, OutputType, TraceType] = Field(
        ...,
        description="The inner check whose result will be inverted.",
    )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Run the inner check and invert its pass/fail result.

        Error and skip results are passed through without inversion.

        Parameters
        ----------
        trace : TraceType
            The trace to evaluate against.

        Returns
        -------
        CheckResult
            Inverted result (pass→fail, fail→pass). Error/skip unchanged.
        """
        result = await self.check.run(trace)

        if result.status in (CheckStatus.ERROR, CheckStatus.SKIP):
            return result

        if result.passed:
            return CheckResult.failure(
                message=(
                    "Expected check to fail, but it passed"
                    + (f": {result.message}" if result.message else ".")
                ),
                details=result.details,
            )

        return CheckResult.success(
            message=(
                "Check correctly failed (inverted)"
                + (f": {result.message}" if result.message else ".")
            ),
            details=result.details,
        )


@Check.register("require")
class Require[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType]
):
    """Pass only when a precondition holds and the inner check does not fail.

    A failed precondition is a skip, not a pass and not a failure: the
    scenario never reached a verdict. An inner check that already failed or
    errored is returned as-is, including when the precondition failed, so an
    observed violation is not dropped.

    Attributes
    ----------
    condition : Check
        Precondition. A failure becomes a skip when the inner check did not
        already fail or error.
    check : Check or None
        Check evaluated before the precondition. Omitted, the precondition's
        own pass or failure decides the result.
    """

    condition: Check[InputType, OutputType, TraceType] = Field(
        ...,
        description="Precondition. A failure becomes a skip unless check already failed.",
    )
    check: Check[InputType, OutputType, TraceType] | None = Field(
        default=None,
        description="Optional check run first. Its failure or error wins over a skipped precondition.",
    )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Apply the precondition, keeping an observed failure.

        Parameters
        ----------
        trace : TraceType
            The trace to evaluate against.

        Returns
        -------
        CheckResult
            The inner failure or error, a skip when the precondition failed
            and nothing was violated, or a pass when both succeed.
        """
        if self.check is not None:
            outcome = await self.check.run(trace)
            if not outcome.passed:
                return outcome
            gate = await self.condition.run(trace)
            if gate.failed:
                return _precondition_skip(gate)
            if not gate.passed:
                return gate
            return outcome

        gate = await self.condition.run(trace)
        if gate.failed:
            return _precondition_skip(gate)
        return gate


def _precondition_skip(gate: CheckResult) -> CheckResult:
    message = "Precondition was not met"
    if gate.message:
        message = f"{message}: {gate.message}"
    return CheckResult.skip(message=message, details=gate.details)
