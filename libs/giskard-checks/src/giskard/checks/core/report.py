"""Rich layout of every result: check, test case, scenario and suite.

Result classes expose ``__rich_console__`` and delegate to the ``render_*``
function here; a parent calls its child's renderer instead of formatting it.
The suite pieces are independent renderables so a live run can stream them.
"""

import logging
import re
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.padding import Padding
from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text

from .protocols import RichConsoleProtocol, RichProtocol

if TYPE_CHECKING:
    from .result import (
        CheckResult,
        ScenarioResult,
        SuiteResult,
        TestCaseError,
        TestCaseResult,
    )

ShowTraces = Literal["none", "failed", "all"]

logger = logging.getLogger("giskard")

# Everything a terminal could act on (tab and newline excepted), plus lone surrogates.
_UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")
_ASCII = str.maketrans("✓✗○▰…·—→", "+xo=.-->")

# status value -> (glyph, style)
_GLYPHS = {
    "pass": ("✓", "green"),
    "fail": ("✗", "red"),
    "error": ("!", "yellow"),
    "skip": ("○", "dim"),
}
BAR_WIDTH = 24
_BAR_STYLES = (("passed", "green"), ("failed", "red"), ("errored", "yellow"))


def _fit(text: str, encoding: str) -> str:
    """Make ``text`` inert on a terminal and writable in ``encoding``."""
    text = _UNSAFE.sub(lambda m: repr(m[0])[1:-1], text)
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        text = text.translate(_ASCII).encode(encoding, "replace").decode(encoding)
    return text


class Printable:
    """Sanitize all rendered text: it holds untrusted model and target output."""

    def __init__(self, inner: RenderableType) -> None:
        self.inner = inner

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        for segment in console.render(self.inner, options):
            if segment.control:
                yield segment
            else:
                yield Segment(_fit(segment.text, options.encoding), segment.style)


def safe_print(console: Console, renderable: RenderableType) -> None:
    """Print sanitized; a rendering error must never cost the caller its results."""
    try:
        console.print(Printable(renderable))
    except Exception:
        logger.warning("Could not print part of the suite report", exc_info=True)


class Gutter:
    """Left/right gutter: 1 cell on wide (>= 80 cols) terminals, 0 on compact ones."""

    def __init__(self, inner: RenderableType, top: int = 0) -> None:
        self.inner = inner
        self.top = top

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        pad = 1 if options.max_width >= 80 else 0
        yield Padding(self.inner, (self.top, pad, 0, pad))


def format_duration(ms: int) -> str:
    """Format milliseconds as ``123ms`` or ``1.5s``."""
    return f"{ms}ms" if ms < 1000 else f"{ms / 1000:.1f}s"


class StackedBar:
    """Stacked status bar: proportional ``━`` runs, one per non-zero count.

    Parameters
    ----------
    passed, failed, errored, skipped : int
        Scenario counts (green, red, yellow, dim).
    total : int | None
        Expected count; the unfinished share is drawn as a dim ``─`` track.
    """

    def __init__(
        self,
        passed: int = 0,
        failed: int = 0,
        errored: int = 0,
        skipped: int = 0,
        total: int | None = None,
    ) -> None:
        self.counts = (passed, failed, errored, skipped)
        self.total = total

    def widths(self, width: int) -> list[int]:
        """Run widths per status; they sum to ``width`` unless every count is 0."""
        total = sum(self.counts)
        if total == 0:
            return [0, 0, 0, 0]
        exact = [c * width / total for c in self.counts]
        widths = [int(e) for e in exact]
        # Largest remainder keeps the sum equal to the bar width.
        by_remainder = sorted(
            range(4), key=lambda i: exact[i] - widths[i], reverse=True
        )
        for i in by_remainder[: width - sum(widths)]:
            widths[i] += 1
        # Every non-zero count stays visible: borrow a cell from the widest run.
        for i, c in enumerate(self.counts):
            if c and not widths[i] and width >= sum(1 for n in self.counts if n):
                widths[widths.index(max(widths))] -= 1
                widths[i] = 1
        return widths

    def text(self, width: int) -> Text:
        """The bar as a single-line :class:`Text` of the given width."""
        styles = [s for _, s in _BAR_STYLES] + ["dim"]
        done = sum(self.counts)
        filled = width
        if self.total and done < self.total:
            filled = max(1 if done else 0, round(width * done / self.total))
        bar = Text(no_wrap=True)
        for w, style in zip(self.widths(filled), styles, strict=True):
            if w:
                bar.append("▰" * w, style=style)
        bar.append("▰" * (width - filled), style="grey30")
        return bar


def _first_line(message: str | None) -> str:
    return message.strip().splitlines()[0] if message and message.strip() else ""


def _check_name(check: Any) -> str:
    return str(
        check.details.get("check_name") or check.details.get("check_kind") or "check"
    )


def _problems(result: "ScenarioResult[Any]") -> Iterator[tuple[str, str]]:
    """Yield ``(label, message)`` for every failed/errored item, step by step."""
    for step in result.steps:
        if step.error is not None:
            yield "", step.error.summary()
        for check in step.failures_and_errors:
            yield _check_name(check), check.message or "no message"


def scenario_line(result: "ScenarioResult[Any]") -> RenderableType:
    """One report line: glyph, name, detail, duration right-aligned."""
    status = result.status.value
    glyph, style = _GLYPHS[status]
    body = Text(
        result.scenario_name,
        style=style if status != "pass" else "",
        no_wrap=True,
        overflow="ellipsis",
    )
    reason = result.reason
    if status in ("fail", "error"):
        # An execution error's message already starts with its type.
        label = (
            ""
            if reason is None or any(s.error for s in result.steps)
            else f"{reason.kind}: "
        )
        message = _first_line(reason.message if reason else "") or "no message"
        body.append(f"  {label}{message}", style="dim")
    elif status == "skip":
        detail = f": {_first_line(reason.message)}" if reason else ""
        body.append(f"  skipped{detail}", style="dim")
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    grid.add_column(justify="right", no_wrap=True)
    grid.add_row(
        Text(glyph, style=style),
        body,
        Text(format_duration(result.duration_ms), style="dim"),
    )
    return Gutter(grid)


def _last_frame(traceback: str | None) -> str | None:
    """The last ``File ...`` block of a formatted traceback, or ``None``."""
    if not traceback:
        return None
    lines = traceback.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith("  File ")]
    if not starts:
        return None
    frame: list[str] = []
    for ln in lines[starts[-1] :]:
        if frame and not ln.startswith(" "):
            break
        frame.append(ln)
    return "\n".join(frame)


def _trace_renderable(trace: Any) -> RenderableType:
    if isinstance(trace, RichConsoleProtocol):
        return trace
    if isinstance(trace, RichProtocol):
        return trace.__rich__()
    return Text(repr(trace))


def _check_label(check: "CheckResult") -> Text:
    glyph, style = _GLYPHS[check.status.value]
    return Text.assemble((f"{glyph} ", style), _check_name(check))


def render_check(check: "CheckResult") -> RenderableType:
    """Glyph and name, plus the full message when the check failed or errored."""
    label = _check_label(check)
    if not (check.failed or check.errored):
        return label
    label.stylize("bold")
    return Group(label, Padding(Text(check.message or "no message"), (0, 0, 1, 2)))


def render_error(error: "TestCaseError") -> RenderableType:
    """Summary of an execution error and the frame that raised it."""
    summary = Text(error.summary(), style="yellow")
    frame = _last_frame(error.traceback)
    return Group(summary, Text(frame, style="dim")) if frame else summary


def render_test_case(
    step: "TestCaseResult", *, show_passed: bool = True
) -> RenderableType:
    """Error, then failed checks, then (``show_passed``) the others on one line."""
    parts: list[RenderableType] = []
    if step.error is not None:
        parts.append(render_error(step.error))
    parts.extend(render_check(c) for c in step.failures_and_errors)
    if show_passed:
        others = [_check_label(c) for c in step.results if c.passed or c.skipped]
        if others:
            parts.append(Text(" · ").join(others))
        elif not parts:
            parts.append(Text("no checks", style="dim"))
    return Group(*parts)


def render_scenario(
    result: "ScenarioResult[Any]", *, show_trace: bool = True, standalone: bool = True
) -> RenderableType:
    """Title and test cases, then the trace.

    ``standalone`` adds what the suite report omits or shows on its scenario line:
    passing checks, duration and runs.
    """
    status = result.status.value
    problem = status in ("fail", "error")
    glyph, style = _GLYPHS[status]
    title = Text(f"{glyph} {result.scenario_name}", style=f"{style} bold")
    tags = [t for t in result.tags if t.startswith("Category:")]
    if problem and tags:
        title.append("  " + " ".join(tags), style="dim")
    if standalone:
        title.append(f"  {format_duration(result.duration_ms)}", style="dim")
        if result.multiple_runs > 1:
            title.append(
                f"  runs: {result.runs_executed}/{result.multiple_runs}", style="dim"
            )
    body: list[RenderableType] = []
    if problem or standalone:
        body.extend(
            render_test_case(step, show_passed=standalone) for step in result.steps
        )
    if show_trace:
        body.append(_trace_renderable(result.final_trace))
    return Group(title, Padding(Group(*body), (0, 0, 0, 2)))


def status_counts(passed: int, failed: int, errored: int, skipped: int) -> Text:
    """``5 passed · 4 failed · 1 errored`` with per-status colors."""
    counts = Text()
    for label, n, style in (
        ("passed", passed, "green"),
        ("failed", failed, "red"),
        ("errored", errored, "yellow"),
        ("skipped", skipped, "dim"),
    ):
        if n:
            counts.append(" · " if counts else "", style="dim")
            counts.append(f"{n:,} {label}", style=style)
    if not counts:
        counts.append("no scenarios", style="dim")
    return counts


def suite_summary(result: "SuiteResult") -> RenderableType:
    """Pass-rate row (bar, percentage, status counts) and total duration."""
    tally = result.tally
    counts = status_counts(tally.passed, tally.failed, tally.errored, tally.skipped)
    bar = StackedBar(tally.passed, tally.failed, tally.errored, tally.skipped).text(
        BAR_WIDTH
    )
    grid = Table.grid(padding=(0, 2))
    for justify in ("left", "left", "right"):
        grid.add_column(justify=justify, no_wrap=True)  # type: ignore[arg-type]
    grid.add_column()  # counts wrap rather than truncate the row on narrow terminals
    grid.add_row(Text("pass rate", style="dim"), bar, Text(tally.rate_text), counts)
    grid.add_row(
        Text("duration", style="dim"), Text(format_duration(result.duration_ms)), "", ""
    )
    usage = result.usage
    if usage.total_tokens > 0:
        grid.add_row(
            Text("tokens", style="dim"),
            Text(
                f"in={usage.input_tokens} out={usage.output_tokens} "
                f"total={usage.total_tokens}"
            ),
            "",
            "",
        )
    return Gutter(
        Group(Rule(Text("Summary", style="bold"), align="left", style="dim"), grid),
        top=1,
    )


def suite_header(name: str | None, count: int) -> RenderableType:
    """Header line: suite name and scenario count."""
    return Gutter(
        Rule(
            Text.assemble(
                (name or "Suite", "bold"),
                (f"  {count:,} scenario{'' if count == 1 else 's'}", "dim"),
            ),
            align="left",
            style="dim",
        ),
        top=1,
    )


def suite_report(
    result: "SuiteResult",
    show_traces: ShowTraces = "failed",
    max_entries: int | None = None,
    before_summary: RenderableType | None = None,
) -> Iterator[RenderableType]:
    """Header, scenario lines, Failures / Errors (/ Passed) sections, summary.

    ``before_summary`` is rendered right above the summary (e.g. a group table).

    ``max_entries`` caps failed + errored entries in the end section.
    """
    name = result.suite.name if result.suite is not None else None
    yield suite_header(name, len(result.results))
    for scenario in result.results:
        yield scenario_line(scenario)
    yield from suite_end_section(result, show_traces, max_entries, before_summary)


def suite_end_section(
    result: "SuiteResult",
    show_traces: ShowTraces = "failed",
    max_entries: int | None = None,
    before_summary: RenderableType | None = None,
) -> Iterator[RenderableType]:
    """Everything after the scenario lines: (Passed /) Failures / Errors, summary."""
    yield Text("")

    shown = 0
    sections: Sequence[tuple[str, str]] = (
        ("Passed", "pass"),  # first: failures end up nearest the bottom of the terminal
        ("Failures", "fail"),
        ("Errors", "error"),
    )
    for title, status in sections:
        entries: list[RenderableType] = []
        total = 0
        for scenario in result.results:
            if scenario.status.value != status:
                continue
            total += 1
            if status != "pass" and max_entries is not None and shown >= max_entries:
                continue
            problem = status != "pass"
            show_trace = show_traces == "all" or (show_traces == "failed" and problem)
            if problem or show_trace:
                entry = render_scenario(
                    scenario, show_trace=show_trace, standalone=False
                )
                entries.append(Gutter(Group(entry, Text(""))))
                shown += problem
        # A fully capped section keeps its title, so nothing vanishes silently.
        if entries or (status != "pass" and total):
            count = f"{total:,}"
            if status != "pass" and len(entries) < total:
                count = f"showing {len(entries):,} of {total:,}"
            yield Gutter(
                Rule(
                    Text.assemble(
                        (title, f"bold {_GLYPHS[status][1]}"),
                        (f"  {count}", "dim"),
                    ),
                    align="left",
                    style=_GLYPHS[status][1],
                ),
                top=1,
            )
            yield from entries
    if before_summary is not None:
        yield Gutter(before_summary, top=1)
    yield suite_summary(result)
