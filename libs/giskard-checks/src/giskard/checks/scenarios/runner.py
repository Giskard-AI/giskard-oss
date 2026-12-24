"""Scenario runner for executing sequences of scenario components.

This module provides a runner that executes scenarios using the handle() method
pattern, where components yield Interactions or CheckResults and receive
updated Trace objects via the async generator protocol.
"""

import logging
import time
import traceback
from typing import Any, cast

from giskard.core import (
    scoped_telemetry,
    telemetry_capture,
    telemetry_tag,
)
from pydantic.experimental.missing_sentinel import MISSING

from .._telemetry_props import scenario_shape_properties
from ..core import InteractionGenerationError, Trace
from ..core.exceptions import RecordableInputError
from ..core.interaction import Interact
from ..core.result import (
    STATUS_PAST_TENSE,
    CheckResult,
    ScenarioResult,
    TestCaseError,
    TestCaseResult,
)
from ..core.scenario import DeclaredOutcome, Scenario, Step
from ..core.testcase import TestCase
from ..core.types import Target
from ..utils.inference import _infer_trace_type

# Progress logging is opt-in via the standard logging hierarchy, e.g.
# ``logging.getLogger("giskard").setLevel(logging.INFO)``. It stays silent at
# the default WARNING level, so existing behavior is unchanged. Each record
# carries the scenario name so output remains readable when scenarios run
# concurrently under ``Suite.run(parallel=True)``.
logger = logging.getLogger("giskard")


def _log_step_finished(
    scenario_name: str,
    step_index: int,
    total_steps: int,
    step_result: TestCaseResult,
) -> None:
    if logger.isEnabledFor(logging.INFO):
        logger.info(
            "Scenario %r: step %d/%d %s",
            scenario_name,
            step_index,
            total_steps,
            STATUS_PAST_TENSE[step_result.status.value],
        )


def _validate_multiple_runs(value: int | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("multiple_runs must be an integer greater than or equal to 1")
    if value < 1:
        raise ValueError("multiple_runs must be greater than or equal to 1")
    return value


def _build_steps[InputType, OutputType, TraceType: Trace[Any, Any]](
    scenario: Scenario[InputType, OutputType, TraceType],
    target: Target[InputType, OutputType, TraceType] | MISSING,
) -> list[Step[InputType, OutputType, TraceType]]:
    """Build steps with target bound to Interact outputs where needed.

    If no target is provided, returns the scenario's steps as-is. Otherwise,
    returns new Step objects with interacts that have MISSING outputs
    replaced by the given target.
    """
    target = target if target is not MISSING else scenario.target

    if target is MISSING:
        return scenario.steps

    steps = []
    for step in scenario.steps:
        interacts = []
        for interact in step.interacts:
            if isinstance(interact, Interact) and interact.outputs is MISSING:
                interact = interact.model_copy().set_outputs(target)
            interacts.append(interact)

        steps.append(step.model_copy(update={"interacts": interacts}))

    return steps


def _resolve_trace_type[InputType, OutputType, TraceType: Trace[Any, Any]](
    scenario: Scenario[InputType, OutputType, TraceType],
    run_target: Target[InputType, OutputType, TraceType] | MISSING,
) -> type[TraceType]:
    if scenario.trace_type is not None:
        return scenario.trace_type
    effective_target = run_target if run_target is not MISSING else scenario.target
    inferred = _infer_trace_type(effective_target)
    return cast(type[TraceType], inferred if inferred is not None else Trace)


def _skipped_check_results_for_step[InputType, OutputType, TraceType: Trace[Any, Any]](
    step: Step[InputType, OutputType, TraceType], message: str
) -> list[CheckResult]:
    # A step carrying no checks still has to yield one SKIP result: an empty
    # result list would make TestCaseResult.status report PASS, turning a step
    # that never ran into a green one. Synthetic details keep format_failures
    # from labeling it "Unknown check".
    if not step.checks:
        return [
            CheckResult.skip(
                message=message,
                details={"check_kind": "step", "check_name": "step"},
            )
        ]

    return [
        CheckResult.skip(
            message=message,
            details={
                "check_kind": check.kind,
                "check_name": check.name,
                "check_description": check.description,
                "check_spec": check.to_spec(),
            },
        )
        for check in step.checks
    ]


def _declared_step_result(outcome: DeclaredOutcome) -> TestCaseResult:
    if outcome.status == "errored":
        return TestCaseResult(
            results=[],
            duration_ms=0,
            error=TestCaseError(
                message=outcome.reason,
                exception_type="ScenarioNotGenerated",
                phase="scenario_generation",
            ),
        )
    return TestCaseResult(
        results=[
            CheckResult.skip(
                message=outcome.reason,
                details={"check_kind": "step", "check_name": "step"},
            )
        ],
        duration_ms=0,
    )


class ScenarioRunner:
    """Execute scenarios by running their steps sequentially.

    The runner processes each step: first applies interactions to the trace,
    then runs checks against the resulting trace. Execution stops on the first
    check failure or error.

    Each step is processed as follows:
    1. **Interacts** (InteractionSpec): Add interactions to the trace.
       Specs generate interactions using their `generate()` method. Each yielded
       interaction is added to the trace, and the updated trace is sent back to
       the generator via `asend()`.
    2. **Checks**: Validate the current trace state using their `run()` method.
       If a check fails or errors, execution stops immediately.

    The runner handles exceptions from checks by converting them into
    `CheckResult.error` objects and stopping execution.

    For a `multiple_runs` setting greater than 1, the full scenario is executed
    at most that many times (fresh trace per attempt); each attempt must pass
    for the next to run, otherwise execution stops with that attempt's result.

    Examples
    --------
    ```python
    runner = ScenarioRunner()
    result = await runner.run(scenario)
    result = await runner.run(scenario, target=my_sut, return_exception=True)
    ```
    """

    @scoped_telemetry
    async def _run_once[InputType, OutputType, TraceType: Trace[Any, Any]](
        self,
        scenario: Scenario[InputType, OutputType, TraceType],
        target: Target[InputType, OutputType, TraceType] | MISSING = MISSING,
        return_exception: bool = False,
    ) -> ScenarioResult[TraceType]:
        """Execute one scenario attempt with a fresh trace.

        Parameters
        ----------
        scenario : Scenario
            Scenario whose steps should be executed.
        target : Target or MISSING
            Optional run-specific target overriding the scenario target.
        return_exception : bool
            Whether input-generation errors should be recorded instead of raised.

        Returns
        -------
        ScenarioResult
            Result containing the trace and every materialized step result.
        """
        start_time = time.perf_counter()
        telemetry_tag("giskard_component", "scenario_runner")
        telemetry_tag("giskard_operation", "scenario_run")

        trace_cls = _resolve_trace_type(scenario, target)
        trace = trace_cls(annotations=scenario.annotations)

        if scenario.declared_outcome is not None:
            return ScenarioResult(
                scenario_name=scenario.name,
                steps=[_declared_step_result(scenario.declared_outcome)],
                duration_ms=0,
                final_trace=trace,
                tags=list(scenario.tags),
            )

        steps = _build_steps(scenario, target)
        steps_results: list[TestCaseResult] = []
        has_target = target is not MISSING
        shape_props = scenario_shape_properties(
            scenario,
            has_target=has_target,
        )

        telemetry_capture(
            "checks_scenario_run_started",
            properties=shape_props,
        )

        total_steps = len(steps)
        for step_index, step in enumerate(steps, start=1):
            step_start_time = time.perf_counter()
            if logger.isEnabledFor(logging.INFO):
                check_names = (
                    ", ".join(str(check.name or check.kind) for check in step.checks)
                    or "<none>"
                )
                logger.info(
                    "Scenario %r: running step %d/%d (checks: %s)",
                    scenario.name,
                    step_index,
                    total_steps,
                    check_names,
                )

            try:
                for interaction in step.interacts:
                    trace = await trace.with_interaction(interaction)
            except Exception as caught:
                error = caught
                if isinstance(caught, InteractionGenerationError):
                    trace = cast(TraceType, caught.partial_trace)
                    # Report the error that stopped the generator, not the wrapper
                    # the trace raised to hand back its partial progress.
                    if caught.__cause__ is not None:
                        error = caught.__cause__

                recordable = isinstance(error, RecordableInputError)
                if isinstance(error, RecordableInputError) and error.original:
                    error = error.original

                if not (return_exception or recordable):
                    if error is caught:
                        raise
                    # Hide the InteractionGenerationError wrapper without losing
                    # how the generator error was chained. Capture the original
                    # links first: `raise` below re-points __context__ at the
                    # wrapper we are unwrapping.
                    context = error.__context__
                    suppress_context = error.__suppress_context__
                    try:
                        raise error
                    finally:
                        error.__context__ = context
                        error.__suppress_context__ = suppress_context

                step_result = TestCaseResult(
                    results=_skipped_check_results_for_step(
                        step,
                        "Checks were skipped due to input generation failure",
                    ),
                    duration_ms=int((time.perf_counter() - step_start_time) * 1000),
                    last_interaction_index=(
                        len(trace.interactions) - 1 if trace.interactions else None
                    ),
                    error=TestCaseError(
                        message=str(error),
                        exception_type=type(error).__name__,
                        traceback="".join(traceback.format_exception(error)),
                        phase="input_generation",
                    ),
                )
                steps_results.append(step_result)
                _log_step_finished(scenario.name, step_index, total_steps, step_result)
                break

            last_interaction_index = (
                len(trace.interactions) - 1 if trace.interactions else None
            )

            test_case = TestCase(
                trace=trace._scoped_to(trace.active_session),
                checks=step.checks,
            )
            step_result = await test_case.run(return_exception)
            step_result = step_result.model_copy(
                update={"last_interaction_index": last_interaction_index}
            )
            steps_results.append(step_result)

            _log_step_finished(scenario.name, step_index, total_steps, step_result)

            # Stop on FAIL or ERROR. A SKIP is not a verdict (see AllOf
            # after #2723), so later steps still run — otherwise
            # [PASS, SKIP, …] is rolled up to PASS and a later failure
            # never executes (issue #2968).
            if step_result.failed or step_result.errored:
                break

        if len(steps_results) < len(steps):
            # Skipped steps own no new interaction; point them at the trace as it stood
            # when execution stopped so the index is never left unset.
            skipped_last_interaction_index = (
                len(trace.interactions) - 1 if trace.interactions else None
            )
            for i in range(len(steps_results), len(steps)):
                step_result = TestCaseResult(
                    results=_skipped_check_results_for_step(
                        steps[i],
                        f"Step {i + 1} was skipped due to previous failure",
                    ),
                    duration_ms=0,
                    last_interaction_index=skipped_last_interaction_index,
                )
                steps_results.append(step_result)

        end_time = time.perf_counter()
        duration_ms = int((end_time - start_time) * 1000)

        result = ScenarioResult(
            scenario_name=scenario.name,
            steps=steps_results,
            duration_ms=duration_ms,
            final_trace=trace,
            tags=list(scenario.tags),
        )

        telemetry_capture(
            "checks_scenario_run_finished",
            properties={
                **shape_props,
                "outcome_status": result.status.value,
                "duration_ms": duration_ms,
            },
        )

        return result

    async def run[InputType, OutputType, TraceType: Trace[Any, Any]](
        self,
        scenario: Scenario[InputType, OutputType, TraceType],
        target: Target[InputType, OutputType, TraceType] | MISSING = MISSING,
        return_exception: bool = False,
        multiple_runs: int | None = None,
    ) -> ScenarioResult[TraceType]:
        """Execute a scenario up to N times, stopping on the first non-passing run.

        Each run is executed independently with a fresh trace. The scenario is
        run at most ``multiple_runs`` times when every run passes; otherwise
        execution stops on the first run whose outcome is not PASS (FAIL, ERROR,
        or SKIP). This is not a "retry until success" strategy.

        Parameters
        ----------
        scenario : Scenario
            The scenario to execute.
        target : Target | MISSING, optional
            Optional target override used to replace ``MISSING`` interaction outputs.
        return_exception : bool
            If True, return results even when exceptions occur instead of raising.
        multiple_runs : int | None
            Optional cap on full scenario executions. When provided, it overrides
            the scenario-level `multiple_runs` value.

        Returns
        -------
        ScenarioResult
            Results from the last run executed, updated with multi-run metadata.
        """

        configured_runs = (
            _validate_multiple_runs(multiple_runs) or scenario.multiple_runs
        )
        start_time = time.perf_counter()
        last_result: ScenarioResult[TraceType] | None = None

        for attempt in range(1, configured_runs + 1):
            result = await self._run_once(
                scenario,
                target=target,
                return_exception=return_exception,
            )
            last_result = result

            if not result.passed:
                end_time = time.perf_counter()
                return result.model_copy(
                    update={
                        "duration_ms": int((end_time - start_time) * 1000),
                        "multiple_runs": configured_runs,
                        "runs_executed": attempt,
                    }
                )

        if last_result is None:  # Defensive: configured_runs validation prevents this.
            raise RuntimeError("Scenario did not execute any runs")

        end_time = time.perf_counter()
        return last_result.model_copy(
            update={
                "duration_ms": int((end_time - start_time) * 1000),
                "multiple_runs": configured_runs,
                "runs_executed": configured_runs,
            }
        )


_default_runner = ScenarioRunner()


def get_runner() -> ScenarioRunner:
    """Return the default process-wide `ScenarioRunner` instance.

    This function provides access to a singleton runner instance that is used
    by default when executing scenarios and test cases. The same runner instance
    is reused across all executions within a process.

    Returns
    -------
    ScenarioRunner
        The default scenario runner instance.
    """
    return _default_runner
