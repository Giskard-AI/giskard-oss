"""Result models for checks, test cases, scenarios and suites.

``CheckStatus`` has four states: ``PASS``, ``FAIL``, ``ERROR`` and ``SKIP``.
ERROR and SKIP mean *no verdict was reached*: branch on ``status`` (or the
explicit ``failed`` / ``errored`` / ``skipped`` properties) rather than on
``not passed``, keep the four states distinct in exports, and exclude SKIP
from pass-rate denominators. Rollups still use priority (ERROR > FAIL >
all-SKIP > PASS), so a mix of PASS and SKIP remains PASS — only an all-SKIP
collection becomes SKIP.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

if TYPE_CHECKING:
    from giskard.checks.scenarios.suite import Suite

from pydantic import BaseModel, ConfigDict, Field, computed_field
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..settings import get_settings
from .interaction import Trace
from .report import (
    BAR_WIDTH,
    Gutter,
    Printable,
    ShowTraces,
    StackedBar,
    render_check,
    render_scenario,
    render_test_case,
    safe_print,
    status_counts,
    suite_report,
)

STATUS_SUMMARY_ORDER: tuple[tuple[str, str], ...] = (
    ("error", "errored"),
    ("fail", "failed"),
    ("skip", "skipped"),
    ("pass", "passed"),
)


STATUS_PAST_TENSE: Mapping[str, str] = dict(STATUS_SUMMARY_ORDER)


class CheckStatus(str, Enum):
    """Outcome categories for a check execution."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIP = "skip"


class Metric(BaseModel):
    """A named metric value captured during check execution.

    Metrics provide a way to attach quantitative measurements to check results,
    such as performance timings, confidence scores, or other numerical values
    that provide additional context about the check execution.

    Attributes
    ----------
    name : str
        The name/identifier of the metric
    value : float
        The numerical value of the metric
    """

    name: str
    value: float


class BaseResult(BaseModel, frozen=True):
    def print_report(self, console: Console | None = None) -> None:
        """Format the result as a report."""
        console = console or Console()
        console.print(Printable(self))  # pyright: ignore[reportArgumentType]


class CheckResult(BaseResult, frozen=True):
    """Immutable result produced by running a `Check`.

    Attributes
    ----------
    status : CheckStatus
        Outcome status of the check.
    message : str or None
        Optional short message to surface to users (e.g., success/failure reason).
    metrics : list[Metric]
        Auxiliary metrics captured by the check.
    details : dict[str, Any]
        Arbitrary structured payload with additional context (e.g., failure reasons,
        timings, and any metadata the check wishes to include).
    passed : bool
        True if ``status`` is ``PASS``.
    failed : bool
        True if ``status`` is ``FAIL``.
    errored : bool
        True if ``status`` is ``ERROR``.
    skipped : bool
        True if ``status`` is ``SKIP``.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    status: CheckStatus = Field(..., description="Check status")
    message: str | None = Field(default=None, description="Check message")
    metrics: list[Metric] = Field(default_factory=list, description="Check metric")
    details: dict[str, Any] = Field(default_factory=dict, description="Check details")

    # Convenience constructors
    @classmethod
    def success(
        cls,
        *,
        message: str | None = None,
        details: dict[str, Any] | None = None,
        metrics: list[Metric] | None = None,
    ) -> "CheckResult":
        """Construct a successful result.

        Parameters mirror the fields on the model. `details` is normalized to
        an empty map if not provided.
        """
        return cls(
            status=CheckStatus.PASS,
            message=message,
            details={} if details is None else details,
            metrics=metrics or [],
        )

    @classmethod
    def failure(
        cls,
        *,
        message: str | None = None,
        details: dict[str, Any] | None = None,
        metrics: list[Metric] | None = None,
    ) -> "CheckResult":
        """Construct a failure result."""
        return cls(
            status=CheckStatus.FAIL,
            message=message,
            details={} if details is None else details,
            metrics=metrics or [],
        )

    @classmethod
    def skip(
        cls,
        *,
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> "CheckResult":
        """Construct a skipped result (e.g., precondition not met)."""
        return cls(
            status=CheckStatus.SKIP,
            message=message,
            details={} if details is None else details,
        )

    @classmethod
    def error(
        cls,
        *,
        message: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> "CheckResult":
        """Construct an error result from an exception or unexpected condition."""
        return cls(
            status=CheckStatus.ERROR,
            message=message,
            details={} if details is None else details,
        )

    @property
    def passed(self) -> bool:
        """Return True if `status` is `PASS`."""
        return self.status == CheckStatus.PASS

    @property
    def failed(self) -> bool:
        """Return True if `status` is `FAIL`."""
        return self.status == CheckStatus.FAIL

    @property
    def errored(self) -> bool:
        """Return True if `status` is `ERROR`."""
        return self.status == CheckStatus.ERROR

    @property
    def skipped(self) -> bool:
        """Return True if `status` is `SKIP`."""
        return self.status == CheckStatus.SKIP

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield render_check(self)


class ScenarioStatus(str, Enum):
    """Outcome categories for a scenario execution."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIP = "skip"


class ScenarioReason(NamedTuple):
    """Why a scenario did not pass."""

    kind: str
    """Name of the check, or type of the execution error."""
    message: str


class ScenarioResult[TraceType: Trace](BaseResult, frozen=True):  # pyright: ignore[reportMissingTypeArgument]
    """Result of executing an entire scenario.

    Attributes
    ----------
    scenario_name : str
        Name of the scenario that was executed.
    steps : list[TestCaseResult]
        Ordered list of test case results produced during execution.
    duration_ms : int
        Total execution time in milliseconds.
    final_trace : TraceType
        Trace state after execution, containing all interactions that occurred.
    multiple_runs : int
        Configured upper bound on full scenario executions for this invocation.
    runs_executed : int
        How many full scenario executions ran before stopping (≤ ``multiple_runs``).
    status : ScenarioStatus
        Aggregated outcome of the scenario derived from its steps.
    passed : bool
        True when all steps passed, or when there are no steps.
    failed : bool
        True when at least one step failed and none errored.
    errored : bool
        True when at least one step errored.
    skipped : bool
        True when all steps were skipped.
    """

    scenario_name: str = Field(..., description="Scenario name")
    steps: list["TestCaseResult"]  # TODO: rename to test_cases
    duration_ms: int = Field(..., description="Total execution time in milliseconds")
    final_trace: TraceType = Field(..., description="Final trace state after execution")
    multiple_runs: int = Field(
        default=1,
        description="Configured maximum full scenario executions for this invocation.",
    )
    runs_executed: int = Field(
        default=1,
        description="Full scenario executions that ran before stopping (at most multiple_runs).",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Snapshot of scenario tags at run time.",
    )

    @computed_field
    @property
    def status(self) -> ScenarioStatus:
        """The status of the scenario."""
        if not self.steps:
            return ScenarioStatus.PASS

        # Priority-based evaluation
        if any(step.errored for step in self.steps):
            return ScenarioStatus.ERROR
        if any(step.failed for step in self.steps):
            return ScenarioStatus.FAIL
        if all(step.skipped for step in self.steps):
            return ScenarioStatus.SKIP

        return ScenarioStatus.PASS

    @property
    def passed(self) -> bool:
        """True when all steps passed."""
        return self.status == ScenarioStatus.PASS

    @property
    def failed(self) -> bool:
        """True when at least one step failed and none errored."""
        return self.status == ScenarioStatus.FAIL

    @property
    def errored(self) -> bool:
        """True when at least one step errored."""
        return self.status == ScenarioStatus.ERROR

    @property
    def skipped(self) -> bool:
        """True when all steps were skipped."""
        return self.status == ScenarioStatus.SKIP

    @property
    def reason(self) -> ScenarioReason | None:
        """The first item explaining ``status``.

        None when the scenario passed, or was skipped without a message.
        """
        if self.passed:
            return None
        for step in self.steps:
            if self.errored and step.error is not None:
                return ScenarioReason(step.error.exception_type, step.error.summary())
            for check in step.results:
                if check.status.value != self.status.value:
                    continue
                if self.skipped and not check.message:
                    continue
                kind = check.details.get("check_name") or check.details.get(
                    "check_kind"
                )
                return ScenarioReason(str(kind or "check"), check.message or "")
        return None

    @property
    def failures_and_errors(self) -> list["TestCaseResult"]:
        """Return a list of test case results that failed or errored."""
        return [step for step in self.steps if step.failed or step.errored]

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield render_scenario(self)


class TestCaseStatus(str, Enum):
    """Outcome categories for a test case execution."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIP = "skip"


class TestCaseError(BaseModel, frozen=True):
    """Captures why a test case failed to execute."""

    message: str
    exception_type: str
    traceback: str | None = None
    phase: str | None = None

    def summary(self) -> str:
        """One-line description: ``<ExceptionType>[ during <phase>]: <message>``."""
        phase = f" during {self.phase}" if self.phase else ""
        return f"{self.exception_type}{phase}: {self.message}"


class TestCaseResult(BaseResult, frozen=True):
    """Immutable summary of a test case execution with full run history.

    Attributes
    ----------
    results : list[CheckResult]
        Check results produced during the test case execution.
    duration_ms : int
        Total execution time in milliseconds.
    last_interaction_index : int | None
        0-based index, in the scenario's final trace, of the last interaction
        this step added before its checks ran. ``None`` when the step added no
        interactions (e.g. skipped). Consumers (such as the Giskard Hub upload
        flow) use this to attribute check results to a specific interaction.
    error : TestCaseError | None
        Execution error that prevented the test case from running normally,
        such as an input-generation failure.
    status : TestCaseStatus
        Aggregated outcome of the test case derived from its results.
    passed : bool
        True when all checks passed, or when there are no checks.
    failed : bool
        True when at least one check failed and none errored.
    errored : bool
        True when at least one check errored.
    skipped : bool
        True when all checks were skipped.
    """

    results: list[CheckResult] = Field(..., description="Check results for each run")
    duration_ms: int = Field(..., description="Total execution time in milliseconds")
    last_interaction_index: int | None = Field(
        default=None,
        description=(
            "0-based index of the last trace interaction added by this step's "
            "interacts before checks ran; None when no interactions were added."
        ),
    )
    error: TestCaseError | None = Field(
        default=None,
        description=(
            "Execution error that prevented this test case from running normally."
        ),
    )

    @computed_field
    @property
    def status(self) -> TestCaseStatus:
        """The status of the test case."""
        if self.error is not None:
            return TestCaseStatus.ERROR
        if not self.results:
            return TestCaseStatus.PASS

        # Priority-based evaluation
        if any(r.errored for r in self.results):
            return TestCaseStatus.ERROR
        if any(r.failed for r in self.results):
            return TestCaseStatus.FAIL
        if all(r.skipped for r in self.results):
            return TestCaseStatus.SKIP

        return TestCaseStatus.PASS

    @property
    def passed(self) -> bool:
        """True when all checks passed in the final run, or when there are no checks."""
        return self.status == TestCaseStatus.PASS

    @property
    def failed(self) -> bool:
        """True when at least one check failed and none errored in the final run."""
        return self.status == TestCaseStatus.FAIL

    @property
    def errored(self) -> bool:
        """True when at least one check errored in the final run."""
        return self.status == TestCaseStatus.ERROR

    @property
    def skipped(self) -> bool:
        """True when all checks were skipped in the final run."""
        return self.status == TestCaseStatus.SKIP

    @property
    def failures_and_errors(self) -> list[CheckResult]:
        """Return a list of check results that failed or errored."""
        return [result for result in self.results if result.failed or result.errored]

    def format_failures(self) -> list[str]:
        """Format non-passing check results into readable messages (FAIL, ERROR, and SKIP).

        Returns
        -------
        list[str]
            List of formatted messages for every check that did not reach a PASS
            verdict, including skipped checks. Each message includes the check
            name/kind, its status and the reason. This is the diagnostic
            superset used by ``assert_passed``; ``failures_and_errors``
            intentionally excludes SKIP.
        """
        failure_messages: list[str] = []
        if self.error is not None:
            failure_messages.append(f"Test case ERRORED: {self.error.summary()}")
        for result in self.results:
            # SKIP is reported too: a skipped check reached no verdict, so
            # omitting it would render a non-passing test case as unexplained.
            if result.passed:
                continue
            check_name: str = result.details.get("check_name") or result.details.get(
                "check_kind", "Unknown check"
            )
            status = STATUS_PAST_TENSE[result.status.value].upper()
            message = result.message or "No specific error message provided"
            failure_messages.append(f"{check_name} {status}: {message}")
        return failure_messages

    def assert_passed(self) -> None:
        """Assert that the test case passed, raising an AssertionError with formatted failure messages if not.

        This is a convenience method for test code that combines the assertion check
        with formatted error reporting. It's equivalent to:

        ```python
        assert result.passed, result.format_failures()
        ```

        Raises
        ------
        AssertionError
            If the test case did not pass, with formatted failure messages as the error message.
        """
        if not self.passed:
            failure_messages = self.format_failures()
            error_msg = "Test case failed with the following errors:\n" + "\n".join(
                failure_messages
            )
            raise AssertionError(error_msg)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield render_test_case(self)


class AttemptStats(BaseModel, frozen=True):
    """How scenarios fared on one ``multiple_runs`` attempt.

    One row of :meth:`SuiteResult.attempt_statistics`. A scenario is
    counted in ``reached`` for every attempt it executed. Because the default
    runner stops at the first non-passing attempt, a failed scenario's
    ``runs_executed`` is the attempt it first failed on; errors and skips are
    counted the same way, but kept separate from failures.

    Attributes
    ----------
    reached : int
        Scenarios that executed this attempt.
    first_failed : int
        Scenarios that passed every earlier attempt and first failed here.
    errored : int
        Scenarios that passed every earlier attempt and first errored here.
    skipped : int
        Scenarios that passed every earlier attempt and were first skipped
        here (all steps skipped, so no verdict was reached).
    completed : int
        Scenarios that passed this attempt and stopped because it was their
        ``multiple_runs`` limit. This keeps a shorter limit separate from a
        failure: such a scenario simply never reached later attempts, so it
        is in neither their ``reached`` count nor their failure count.
    """

    reached: int = Field(ge=0)
    first_failed: int = Field(default=0, ge=0)
    errored: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    completed: int = Field(default=0, ge=0)


class SuiteResult(BaseResult, frozen=True):
    """Aggregate result object for the suite.

    Attributes
    ----------
    results : list[ScenarioResult]
        Scenario results produced during the suite execution.
    duration_ms : int
        Total execution time in milliseconds.
    suite : Suite | None
        The Suite that produced this result. Excluded from serialization
        (``None`` after a serialize/deserialize round-trip).
    recommendation : str | None
        Optional Markdown-friendly guidance attached by scan or suite producers.
    passed_count : int
        Number of scenarios that passed.
    failed_count : int
        Number of scenarios that failed.
    errored_count : int
        Number of scenarios that errored.
    skipped_count : int
        Number of scenarios that were skipped.
    pass_rate : float | None
        ``passed / (passed + failed)``, matching the Giskard Hub. Errored and
        skipped scenarios are excluded; None when nothing passed or failed.
    """

    results: list[ScenarioResult[Any]] = Field(
        ..., description="List of scenario results"
    )
    duration_ms: int = Field(..., description="Total execution time in milliseconds")
    suite: "Suite[Any, Any] | None" = Field(
        default=None, exclude=True, description="The Suite that produced this result"
    )
    recommendation: str | None = Field(
        default=None,
        description="Optional Markdown-friendly recommendation for this suite result",
    )

    @property
    def tally(self) -> "GroupStats":
        """Counts and pass rate over all scenarios."""
        return GroupStats.of(self.results)

    @computed_field
    @property
    def passed_count(self) -> int:
        """Number of passed scenarios."""
        return self.tally.passed

    @computed_field
    @property
    def failed_count(self) -> int:
        """Number of failed scenarios."""
        return self.tally.failed

    @computed_field
    @property
    def errored_count(self) -> int:
        """Number of errored scenarios."""
        return self.tally.errored

    @computed_field
    @property
    def skipped_count(self) -> int:
        """Number of skipped scenarios."""
        return self.tally.skipped

    @computed_field
    @property
    def pass_rate(self) -> float | None:
        """The pass rate of the suite: passed / (passed + failed).

        Errored and skipped scenarios are excluded, as in the Giskard Hub. None
        when no scenario passed or failed.
        """
        return self.tally.pass_rate

    @property
    def failures_and_errors(self) -> list[ScenarioResult[Any]]:
        """Return a list of scenario results that failed or errored."""
        return [r for r in self.results if r.failed or r.errored]

    def attempt_statistics(self) -> dict[int, AttemptStats]:
        """Show how many scenarios first failed on each attempt.

        With ``multiple_runs=3``, this answers "how many failures would I
        have missed if I had stopped after one run?" from the stored
        ``runs_executed`` and final status alone, with no extra model calls.
        The default runner stops at the first non-passing attempt, so a
        scenario that failed with ``runs_executed=2`` passed attempt 1 and
        first failed on attempt 2. Errors and skips stop the runner too, but
        they are not failures, so they get their own counts; a scenario
        whose ``multiple_runs`` limit is shorter than the rest of the suite
        is counted in ``completed`` on its last attempt and in no
        later row. Classification follows the final scenario status, so an
        attempt that both failed and errored counts as errored, matching
        :attr:`ScenarioResult.status`.

        Returns
        -------
        dict[int, AttemptStats]
            One entry per attempt, keyed by 1-based attempt number from 1
            to the largest ``multiple_runs`` in the suite (later entries may
            have ``reached=0`` if every scenario stopped earlier). Empty
            when the suite has no results.

        Raises
        ------
        ValueError
            If a result cannot have come from the stop-on-first-non-pass
            runner -- for example it passed before reaching its
            ``multiple_runs`` limit, or ``runs_executed`` is outside
            ``1..multiple_runs`` -- because its first-failure attempt cannot
            be inferred from the stored fields.

        Examples
        --------
        Failures a single run would have missed:

        ```python
        missed = sum(
            stats.first_failed
            for attempt, stats in result.attempt_statistics().items()
            if attempt > 1
        )
        ```
        """
        if not self.results:
            return {}

        for result in self.results:
            if not 1 <= result.runs_executed <= result.multiple_runs:
                raise ValueError(
                    f"Scenario {result.scenario_name!r} has "
                    f"runs_executed={result.runs_executed} outside "
                    f"1..multiple_runs={result.multiple_runs}; cannot infer "
                    "its first-failure attempt."
                )
            if result.passed and result.runs_executed != result.multiple_runs:
                raise ValueError(
                    f"Scenario {result.scenario_name!r} passed after "
                    f"{result.runs_executed} of {result.multiple_runs} runs; "
                    "the default runner only stops early on a non-passing "
                    "attempt, so its later attempts are unknown."
                )

        max_attempt = max(result.multiple_runs for result in self.results)
        # Index 0 is unused so counts can be keyed by attempt number.
        ended_on = [0] * (max_attempt + 1)
        first_failed = [0] * (max_attempt + 1)
        errored = [0] * (max_attempt + 1)
        skipped = [0] * (max_attempt + 1)
        completed = [0] * (max_attempt + 1)

        for result in self.results:
            ended_on[result.runs_executed] += 1
            if result.failed:
                first_failed[result.runs_executed] += 1
            elif result.errored:
                errored[result.runs_executed] += 1
            elif result.skipped:
                skipped[result.runs_executed] += 1
            else:  # Passed, so runs_executed is its multiple_runs limit.
                completed[result.runs_executed] += 1

        rows: dict[int, AttemptStats] = {}
        reached = 0
        # A scenario reached attempt N exactly when it ended on N or later.
        for attempt in range(max_attempt, 0, -1):
            reached += ended_on[attempt]
            rows[attempt] = AttemptStats(
                reached=reached,
                first_failed=first_failed[attempt],
                errored=errored[attempt],
                skipped=skipped[attempt],
                completed=completed[attempt],
            )
        return dict(sorted(rows.items()))

    def to_junit_xml(self, path: str | Path | None = None) -> str:
        from ..export.junit import to_junit_xml

        return to_junit_xml(self, path=path)

    def to_hub_format(self) -> dict[str, Any]:
        """Convert the suite result into a JSON-serializable Giskard Hub payload.

        The returned dict can be passed directly to
        :meth:`giskard_hub.HubClient.evaluations.upload` to upload the suite
        result to the Hub.
        """
        from ..export.hub import to_hub_format

        return to_hub_format(self)

    def group_by(self, key: str) -> "GroupedSuiteResult":
        """Group results by a tag key and return a GroupedSuiteResult.

        A scenario may appear in multiple buckets if it carries several tags with
        the same key (e.g. ``["Category:Hallucination", "Category:Adversarial"]``).
        This is intentional: a scenario that tests two vulnerabilities affects both
        pass rates. Totals across buckets may therefore exceed the number of scenarios.
        Scenarios with no tag matching ``key`` go into the ``None`` bucket.

        Parameters
        ----------
        key : str
            The tag key to group by (e.g. ``"Category"``).

        Returns
        -------
        GroupedSuiteResult
            Wrapper holding this result, the key, and per-group stats.
        """

        buckets: defaultdict[str | None, list[ScenarioResult[Any]]] = defaultdict(list)

        for result in self.results:
            matched_values: set[str] = set()
            for tag in result.tags:
                tag_key, tag_value = _parse_tag(tag)
                if tag_key == key:
                    matched_values.add(tag_value)
            for val in matched_values or {None}:
                buckets[val].append(result)

        groups = {
            bucket_key: GroupStats.of(results, name=bucket_key)
            for bucket_key, results in buckets.items()
        }

        return GroupedSuiteResult(suite_result=self, key=key, groups=groups)

    def print_report(
        self,
        console: Console | None = None,
        group_by: str | None = None,
        show_traces: ShowTraces = "failed",
    ) -> None:
        """Print the suite report, optionally with a grouped pass-rate table.

        Parameters
        ----------
        console : Console | None
            Rich console to use. Defaults to a new Console().
        group_by : str | None
            Tag key to group by (e.g. ``"Category"``). When set, adds a
            per-group pass-rate table after the standard report, before the
            recommendation.
        show_traces : {"none", "failed", "all"}
            Which scenarios get their trace in the end section: none, failed
            and errored ones (default), or all. Check messages are always shown.
        """
        console = console or Console()
        table = self.group_by(group_by).table() if group_by is not None else None
        view = _ReportView(self, show_traces, table)
        # One at a time, so a renderable that fails only loses itself.
        for renderable in view.renderables():
            safe_print(console, renderable)

    def print_breakdown(
        self, console: Console | None = None, group_by: str | None = None
    ) -> None:
        """Print what ``Suite.run(verbose=True)`` leaves out of its report.

        That is the per-group pass-rate table (when ``group_by`` is set) and the
        recommendation. Use :meth:`print_report` for the whole report.
        """
        console = console or Console()
        if group_by is not None:
            safe_print(console, Gutter(self.group_by(group_by).table(), top=1))
        for renderable in _recommendation_renderables(self.recommendation):
            safe_print(console, renderable)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield from _ReportView(self, "failed").__rich_console__(console, options)


class _ReportView:
    """Single suite report: report, optional grouped table, then recommendation."""

    result: SuiteResult
    show_traces: ShowTraces
    table: Table | None

    def __init__(
        self,
        result: SuiteResult,
        show_traces: ShowTraces,
        table: Table | None = None,
    ) -> None:
        self.result = result
        self.show_traces = show_traces
        self.table = table

    def renderables(self) -> Iterator[RenderableType]:
        yield from _suite_report_renderables(self.result, self.show_traces, self.table)
        yield from _recommendation_renderables(self.result.recommendation)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield from map(Printable, self.renderables())


def _suite_report_renderables(
    result: SuiteResult, show_traces: ShowTraces, table: Table | None = None
) -> Iterator[RenderableType]:
    yield from suite_report(
        result,
        show_traces,
        max_entries=get_settings().max_reported_failures,
        before_summary=table,
    )


def _parse_tag(tag: str) -> tuple[str, str]:
    key, _, value = tag.partition(":")
    return key, value


class GroupStats(BaseModel, frozen=True):
    """Scenario counts and pass rate, for a tag-value bucket or a whole run.

    Mirrors Hub's Metric shape.
    """

    name: str | None = None
    passed: int = 0
    failed: int = 0
    errored: int = 0
    skipped: int = 0

    @classmethod
    def of(
        cls, results: Iterable["ScenarioResult[Any]"], name: str | None = None
    ) -> "GroupStats":
        """Tally scenario results by status."""
        counts = Counter(r.status for r in results)
        return cls(
            name=name,
            passed=counts[ScenarioStatus.PASS],
            failed=counts[ScenarioStatus.FAIL],
            errored=counts[ScenarioStatus.ERROR],
            skipped=counts[ScenarioStatus.SKIP],
        )

    @property
    def rate_text(self) -> str:
        """The pass rate for display; ``100.0%`` only when nothing failed."""
        if self.pass_rate is None:
            return "—"
        text = f"{self.pass_rate:.1%}"
        return "99.9%" if self.failed and text == "100.0%" else text

    @computed_field
    @property
    def total(self) -> int:
        """Total scenarios in this bucket (passed + failed + errored + skipped)."""
        return self.passed + self.failed + self.errored + self.skipped

    @computed_field
    @property
    def non_skipped(self) -> int:
        """Scenarios that were not skipped (passed + failed + errored)."""
        return self.total - self.skipped

    @computed_field
    @property
    def pass_rate(self) -> float | None:
        """``passed / (passed + failed)``; None when nothing passed or failed."""
        decided = self.passed + self.failed
        if decided == 0:
            return None
        return self.passed / decided


class GroupedSuiteResult(BaseResult, frozen=True):
    """SuiteResult grouped by a tag key, with per-group stats and Rich table."""

    suite_result: SuiteResult
    key: str
    groups: dict[str | None, GroupStats]

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield from _ReportView(
            self.suite_result, "failed", self.table()
        ).__rich_console__(console, options)

    def table(self) -> Table:
        """Per-group pass-rate table."""
        table = Table.grid(padding=(0, 2))
        table.title = Text(f"BY {self.key.upper()}", style="dim")
        table.title_justify = "left"
        for justify in ("left", "left", "right"):
            table.add_column(justify=justify, no_wrap=True)  # type: ignore[arg-type]
        table.add_column()  # counts wrap rather than truncate the row

        for group_value, stats in self.groups.items():
            if group_value is None:
                display_name = "(untagged)"
            elif group_value == "":
                display_name = "true"
            else:
                display_name = group_value
            bar = StackedBar(
                stats.passed, stats.failed, stats.errored, stats.skipped
            ).text(BAR_WIDTH)
            table.add_row(
                Text(display_name, style="dim"),
                bar,
                Text(stats.rate_text),
                status_counts(stats.passed, stats.failed, stats.errored, stats.skipped),
            )

        return table


def _recommendation_renderables(
    recommendation: str | None,
) -> Iterator[RenderableType]:
    if recommendation and recommendation.strip():
        yield _recommendation_panel(recommendation)


def _recommendation_panel(recommendation: str) -> Panel:
    return Panel(
        Markdown(recommendation),
        title="Recommendation",
        border_style="blue",
    )
