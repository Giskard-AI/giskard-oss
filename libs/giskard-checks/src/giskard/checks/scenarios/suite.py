import asyncio
import os
import time
from contextlib import nullcontext
from typing import Any, Generic, Self, TypeVar

from giskard.core import telemetry_capture, telemetry_run_context, telemetry_tag
from giskard.llm.usage import collect_usage
from pydantic import BaseModel, Field
from pydantic.experimental.missing_sentinel import MISSING
from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from .._telemetry_props import suite_shape_properties
from ..core._run_sync import run_sync as _run_sync
from ..core.interaction import Trace
from ..core.report import (
    Gutter,
    Printable,
    ShowTraces,
    StackedBar,
    format_duration,
    safe_print,
    scenario_line,
    suite_end_section,
    suite_header,
)
from ..core.result import GroupStats, ScenarioResult, SuiteResult
from ..core.scenario import Scenario
from ..core.types import Target
from ..settings import get_settings

InputType = TypeVar("InputType", infer_variance=True)
OutputType = TypeVar("OutputType", infer_variance=True)


class _SuiteDisplay:
    """Streams a verbose suite run: header, one line per finished scenario, report.

    On a terminal, a transient live footer (spinner, stacked bar, counts and the
    running scenarios) sits below the streamed lines and disappears at the end.
    Elsewhere only the lines and the final report are printed.
    """

    def __init__(self, console: Console, name: str, total: int) -> None:
        self.console = console
        self.name = name
        self.total = total
        self.running: list[str] = []
        self.results: list[ScenarioResult[Any]] = []
        self._live: Live | None = None
        self._start = time.perf_counter()

    def __enter__(self) -> "_SuiteDisplay":
        safe_print(self.console, suite_header(self.name, self.total))
        # Interactive footer only on a real TTY: not piped, TERM=dumb or CI=1.
        if (
            self.console.is_terminal
            and not self.console.is_dumb_terminal
            and os.environ.get("CI", "").lower() not in ("1", "true")
        ):
            self._live = Live(
                Printable(self),
                console=self.console,
                transient=True,
                refresh_per_second=10,
            )
            self._live.start()
        return self

    def __exit__(self, *exc: object) -> None:
        if self._live is not None:
            self._live.stop()

    def started(self, name: str) -> None:
        self.running.append(name)

    def finished(self, name: str, result: ScenarioResult[Any]) -> None:
        self.running.remove(name)
        self.results.append(result)
        safe_print(self.console, scenario_line(result))

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        tally = GroupStats.of(self.results)
        done = tally.total
        compact = options.max_width < 80
        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column(no_wrap=True)
        grid.add_column(no_wrap=True)
        if not compact:
            grid.add_column(no_wrap=True)
        grid.add_column(justify="right", no_wrap=True, ratio=1)
        bar = StackedBar(
            tally.passed,
            tally.failed,
            tally.errored,
            tally.skipped,
            total=self.total,
        ).text(12 if compact else 24)
        summary = f"{tally.passed:,} passed · {tally.failed:,} failed · {tally.errored:,} errored"
        if tally.skipped:
            summary += f" · {tally.skipped:,} skipped"
        counts = Text(summary, style="dim")
        elapsed = Text(
            format_duration(int((time.perf_counter() - self._start) * 1000)),
            style="dim",
        )
        # Cyan = what is moving: the spinner.
        spinner = Spinner("dots", text=Text(f" {done:,}/{self.total:,}"), style="cyan")
        grid.add_row(spinner, bar, *([] if compact else [counts]), elapsed)
        yield Gutter(grid, top=1)
        yield Gutter(
            Text(self._running_label(options.max_width - 2), style="dim", no_wrap=True)
        )

    def _running_label(self, width: int) -> str:
        label = "Running: "
        for i, name in enumerate(self.running):
            rest = len(self.running) - i
            suffix = f" +{rest}" if rest > 1 else ""
            piece = ("" if i == 0 else ", ") + name
            if len(label) + len(piece) + len(suffix) > width and i:
                return f"{label} +{rest}"
            label += piece
        return label if self.running else ""


class Suite(BaseModel, Generic[InputType, OutputType]):
    """A suite of scenarios that can be run together with a shared target.

    A suite holds multiple scenarios and can run them serially, optionally
    binding a single target SUT to all scenarios at once. If a target is
    provided at the suite level or during the run call, it overrides any
    scenario-level target.

    Attributes
    ----------
    name : str
        Suite identifier.
    scenarios : list[Scenario]
        List of scenarios to execute.
    target : Target | MISSING
        Optional suite-level target SUT.

    Examples
    --------
    ```python
    from giskard.checks import Suite, Scenario

    scenario1 = Scenario("scenario_1").interact("hello")
    scenario2 = Scenario("scenario_2").interact("hi")

    suite = Suite(name="my_suite", target=my_sut)
    suite.append(scenario1).append(scenario2)

    result = await suite.run()
    # pass_rate is None when nothing was evaluated (no scenario passed or failed)
    if result.pass_rate is None:
        print("No scenarios evaluated")
    else:
        print(result.pass_rate)
    ```
    """

    name: str = Field(..., description="Suite name")
    scenarios: list[Scenario[InputType, OutputType, Trace]] = Field(  # pyright: ignore[reportMissingTypeArgument]
        default_factory=list, description="Scenarios in the suite"
    )
    target: Target[InputType, OutputType, Trace[Any, Any]] | MISSING = Field(
        default=MISSING,
        description="Suite-level target SUT that will override any scenario-level target.",
    )

    def append(
        self,
        scenario: Scenario[InputType, OutputType, Trace[Any, Any]],
    ) -> Self:
        """Add a scenario to the suite.

        Parameters
        ----------
        scenario : Scenario
            The scenario to add to the suite.

        Returns
        -------
        Suite
            The suite itself, allowing fluent chaining.
        """
        self.scenarios.append(scenario)
        return self

    def run_sync(
        self,
        target: Target[InputType, OutputType, Trace[Any, Any]] | MISSING = (MISSING),
        return_exception: bool = False,
        parallel: bool = False,
        max_concurrency: int | None = None,
        verbose: bool = True,
        show_traces: ShowTraces = "failed",
        console: Console | None = None,
    ) -> SuiteResult:
        """Blocking version of :meth:`run`, with the same arguments and result.

        Each call creates a new event loop. Targets and checks that retain
        loop-bound state, such as asyncio semaphores, cannot reuse that state
        across calls. Use one async context and :meth:`run` for such objects.

        Raises
        ------
        RuntimeError
            If called while an asyncio event loop is already running. In that
            case, use ``await suite.run(...)`` instead.
        """
        return _run_sync(
            self.run,
            target,
            return_exception,
            parallel,
            max_concurrency,
            verbose,
            show_traces,
            console,
        )

    async def run(
        self,
        target: Target[InputType, OutputType, Trace[Any, Any]] | MISSING = (MISSING),
        return_exception: bool = False,
        parallel: bool = False,
        max_concurrency: int | None = None,
        verbose: bool = True,
        show_traces: ShowTraces = "failed",
        console: Console | None = None,
    ) -> SuiteResult:
        """Run all scenarios in the suite.

        Parameters
        ----------
        target : Target | MISSING, optional
            Override target for all scenarios in the suite. If provided, this
            overrides both the suite-level target and any scenario-level targets.
        return_exception : bool
            If True, return results even when exceptions occur instead of raising.
        parallel : bool
            If True, run scenarios concurrently against the target while
            preserving result order. Defaults to ``False`` (serial execution).
            This controls *suite execution*, not scenario generation
            (``generate_suite`` always runs generators concurrently).
            Scan helpers such as ``quality_scan`` / ``vulnerability_scan``
            pass ``parallel=True`` by default.
        max_concurrency : int | None
            Max concurrent scenarios when ``parallel=True`` (positive int).
            ``None`` (default) is unbounded: all scenarios start at once, so the
            provider's rate limits become the effective cap. When
            ``parallel=False``, a valid value has no effect on scheduling, but
            invalid values are still rejected.
        verbose : bool
            If True (default), print the suite header, one line per scenario as
            it finishes (completion order), then the failures section and the
            summary. On a terminal a transient live footer shows progress and
            the running scenarios. If False, nothing is printed and
            ``show_traces`` is ignored.
        show_traces : {"none", "failed", "all"}
            Which scenarios get their trace in the end section: none, failed
            and errored ones (default), or all. Only used when ``verbose``.
        console : Console | None
            Rich console to print to. Defaults to a new ``Console()``.

        Returns
        -------
        SuiteResult
            Aggregated results from all scenarios.

        Examples
        --------
        ```python
        from giskard.checks import Suite

        suite = Suite(name="my_suite", target=my_sut_v1)
        suite.append(scenario_1).append(scenario_2)
        result_v1 = await suite.run()
        result_v2 = await suite.run(target=my_sut_v2)
        ```
        """
        target = target if target is not MISSING else self.target
        has_target = target is not MISSING

        if max_concurrency is not None:
            if not isinstance(max_concurrency, int) or isinstance(
                max_concurrency, bool
            ):
                raise TypeError("max_concurrency must be None or a positive integer")
            if max_concurrency < 1:
                raise ValueError("max_concurrency must be greater than 0")

        with telemetry_run_context():
            telemetry_tag("giskard_component", "suite")
            telemetry_tag("giskard_operation", "suite_run")

            shape_props = suite_shape_properties(
                scenario_count=len(self.scenarios),
                has_target=has_target,
                parallel=parallel,
            )
            telemetry_capture(
                "checks_suite_run_started",
                properties=shape_props,
            )

            start_time = time.perf_counter()
            display = (
                _SuiteDisplay(console or Console(), self.name, len(self.scenarios))
                if verbose
                else None
            )
            with collect_usage() as usage:
                with display or nullcontext():
                    if parallel:
                        results = await self._run_parallel(
                            target, return_exception, max_concurrency, display
                        )
                    else:
                        results = await self._run_serial(
                            target, return_exception, display
                        )
            end_time = time.perf_counter()

            suite_result = SuiteResult(
                results=results,
                duration_ms=int((end_time - start_time) * 1000),
                suite=self,
                usage=usage.snapshot(),
            )
            if display is not None:
                for renderable in suite_end_section(
                    suite_result, show_traces, get_settings().max_reported_failures
                ):
                    safe_print(display.console, renderable)

            telemetry_capture(
                "checks_suite_run_finished",
                properties={
                    **shape_props,
                    "duration_ms": suite_result.duration_ms,
                    "passed_count": suite_result.passed_count,
                    "failed_count": suite_result.failed_count,
                    "errored_count": suite_result.errored_count,
                    "skipped_count": suite_result.skipped_count,
                },
            )

        return suite_result

    @staticmethod
    async def _run_one(
        scenario: Scenario[InputType, OutputType, Trace[Any, Any]],
        target: Any,
        return_exception: bool,
        display: "_SuiteDisplay | None",
    ) -> ScenarioResult[Trace[Any, Any]]:
        if display is not None:
            display.started(scenario.name)
        result = await scenario.run(target=target, return_exception=return_exception)
        if display is not None:
            display.finished(scenario.name, result)
        return result

    async def _run_serial(
        self,
        target: Any,
        return_exception: bool,
        display: _SuiteDisplay | None,
    ) -> list[ScenarioResult[Trace[Any, Any]]]:
        results: list[ScenarioResult[Trace[Any, Any]]] = []
        for scenario in self.scenarios:
            result = await self._run_one(scenario, target, return_exception, display)
            results.append(result)
        return results

    async def _run_parallel(
        self,
        target: Any,
        return_exception: bool,
        max_concurrency: int | None,
        display: _SuiteDisplay | None,
    ) -> list[ScenarioResult[Trace[Any, Any]]]:
        semaphore = (
            asyncio.Semaphore(max_concurrency) if max_concurrency else nullcontext()
        )

        async def run_scenario(
            scenario: Scenario[InputType, OutputType, Trace[Any, Any]],
        ) -> ScenarioResult[Trace[Any, Any]]:
            async with semaphore:
                return await self._run_one(scenario, target, return_exception, display)

        try:
            async with asyncio.TaskGroup() as task_group:
                tasks = [
                    task_group.create_task(run_scenario(scenario))
                    for scenario in self.scenarios
                ]
        except* Exception as exc_group:
            if len(exc_group.exceptions) == 1:
                raise exc_group.exceptions[0]
            raise
        return [task.result() for task in tasks]


# `SuiteResult.suite` is a forward reference to `Suite`, which is only imported
# under `TYPE_CHECKING` in result.py to avoid a circular import. Rebuild the model
# here, where `Suite` exists at runtime, so Pydantic can resolve the annotation.
SuiteResult.model_rebuild()
