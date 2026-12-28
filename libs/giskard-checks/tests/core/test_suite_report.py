"""Suite report rendering, asserted on the text of a captured non-TTY console."""

import io
from typing import Any
from unittest.mock import PropertyMock

import pytest
from giskard.checks import Equals, Interaction, Scenario, Trace
from giskard.checks.core.report import StackedBar
from giskard.checks.core.result import (
    CheckResult,
    GroupStats,
    ScenarioResult,
    SuiteResult,
    TestCaseError,
    TestCaseResult,
)
from giskard.checks.scenarios.suite import Suite
from rich.console import Console


def _scenario(
    name: str,
    results: list[CheckResult] | None = None,
    *,
    error: TestCaseError | None = None,
    tags: list[str] | None = None,
    duration_ms: int = 5,
) -> ScenarioResult[Any]:
    return ScenarioResult(
        scenario_name=name,
        steps=[
            TestCaseResult(results=results or [], duration_ms=1, error=error),
        ],
        duration_ms=duration_ms,
        final_trace=Trace(interactions=[Interaction(inputs="hi-in", outputs="hi-out")]),
        tags=tags or [],
    )


def _ok(name: str = "Eq") -> CheckResult:
    return CheckResult.success(details={"check_name": name})


def _bad(msg: str = "nope", name: str = "Eq") -> CheckResult:
    return CheckResult.failure(message=msg, details={"check_name": name})


def _suite_result() -> SuiteResult:
    return SuiteResult(
        results=[
            _scenario("good", [_ok()], duration_ms=1500),
            _scenario(
                "bad",
                [_bad("first line\nsecond line")],
                tags=["Category:safety", "other:x"],
            ),
            _scenario(
                "boom",
                error=TestCaseError(
                    message="kaput",
                    exception_type="ValueError",
                    phase="input generation",
                    traceback=(
                        "Traceback (most recent call last):\n"
                        '  File "a.py", line 1, in outer\n    outer()\n'
                        '  File "b.py", line 2, in inner\n    raise ValueError()\n'
                        "ValueError: kaput"
                    ),
                ),
            ),
            _scenario(
                "skip",
                [CheckResult.skip(message="precondition unmet")],
            ),
        ],
        duration_ms=2500,
        suite=Suite(name="my_suite"),
    )


def _report(result: SuiteResult, **kwargs: Any) -> str:
    console = Console(record=True, width=100, force_terminal=False)
    result.print_report(console, **kwargs)
    return console.export_text()


def test_header_and_scenario_lines_in_input_order():
    lines = [ln for ln in _report(_suite_result()).splitlines() if ln.strip()]
    assert "my_suite" in lines[0] and "4 scenarios" in lines[0]
    scenario_lines = [ln for ln in lines if ln.lstrip()[:1] in "✓✗!○"][:4]
    assert [ln.split()[1] for ln in scenario_lines] == ["good", "bad", "boom", "skip"]
    assert scenario_lines[0].lstrip().startswith("✓") and scenario_lines[
        0
    ].rstrip().endswith("1.5s")
    # failed line: check name + first line of the message only
    assert "Eq" in scenario_lines[1] and "first line" in scenario_lines[1]
    assert "second line" not in scenario_lines[1]
    assert scenario_lines[2].lstrip().startswith("!")
    assert "skipped: precondition unmet" in scenario_lines[3]


def test_end_sections_failures_and_errors():
    out = _report(_suite_result())
    assert "Failures" in out and "Errors" in out
    assert "second line" in out  # full message in the end section
    assert "ValueError" in out and "input generation" in out and "kaput" in out
    assert 'File "b.py"' in out and 'File "a.py"' not in out  # last frame only
    assert "Category:safety" in out and "other:x" not in out
    assert "Interaction 1" in out  # trace of failed scenarios


def test_scenario_rows_stay_on_one_line():
    long = "x" * 300
    r = SuiteResult(
        results=[_scenario("wide", [_bad(long)])],
        duration_ms=1,
        suite=Suite(name="s"),
    )
    lines = _report(r).splitlines()
    rows = [ln for ln in lines if ln.lstrip().startswith("✗ wide") and "Eq:" in ln]
    assert len(rows) == 1 and "…" in rows[0]  # truncated, not wrapped
    assert long in "".join(ln.strip() for ln in lines)  # full message kept in detail


def test_sections_have_title_rules_and_summary():
    out = _report(_suite_result())
    for title in ("Failures", "Errors", "Summary"):
        row = next(ln for ln in out.splitlines() if title in ln)
        assert "─" in row
    assert out.index("Failures") < out.index("Errors") < out.index("Summary")
    assert out.index("Summary") < out.index("pass rate")


def test_check_name_and_message_on_separate_lines():
    lines = _report(_suite_result()).splitlines()
    i = next(i for i, ln in enumerate(lines) if ln.strip() == "✗ Eq")
    assert "second line" in "\n".join(lines[i + 1 : i + 4])


def test_show_traces_values():
    r = _suite_result()
    assert out_count(_report(r), "Interaction 1") == 2  # failed + errored only
    assert out_count(_report(r, show_traces="all"), "Interaction 1") == 3
    none = _report(r, show_traces="none")
    assert "Interaction 1" not in none and "second line" in none


def test_all_adds_passed_entry_but_failed_default_does_not():
    r = _suite_result()
    assert "Passed" not in _report(r)
    assert "Passed" in _report(r, show_traces="all")


def test_passed_section_comes_before_failures_and_errors():
    out = _report(_suite_result(), show_traces="all")
    assert out.index("Passed") < out.index("Failures") < out.index("Errors")


def test_no_end_section_when_everything_passes():
    out = _report(SuiteResult(results=[_scenario("a", [_ok()])], duration_ms=1))
    assert "Failures" not in out and "Errors" not in out and "Interaction 1" not in out


def test_summary():
    out = _report(_suite_result())
    assert "1 passed" in out and "1 failed" in out and "1 errored" in out
    assert "pass rate" in out and "50.0%" in out
    assert out.count("errored") == 1
    assert "2.5s" in out


def test_summary_pass_rate_dash_when_undecided():
    out = _report(SuiteResult(results=[], duration_ms=0))
    assert "pass rate" in out and "—" in out


def out_count(text: str, needle: str) -> int:
    return text.count(needle)


def _runs(bar: StackedBar, width: int) -> dict[str, int]:
    console = Console(width=width, force_terminal=True, color_system="standard")
    runs: dict[str, int] = {}
    for seg in console.render(bar.text(width)):
        if seg.style is not None and (seg.style.color or seg.style.dim):
            name = seg.style.color.name if seg.style.color else "dim"
            runs[name] = runs.get(name, 0) + len(seg.text)
    return runs


def test_stacked_bar_proportional_and_sums_to_width():
    runs = _runs(StackedBar(passed=5, failed=3, errored=1, skipped=1), 20)
    assert runs == {"green": 10, "red": 6, "yellow": 2, "dim": 2}


def test_stacked_bar_every_nonzero_count_visible():
    runs = _runs(StackedBar(passed=1000, failed=1, errored=1, skipped=0), 20)
    assert sum(runs.values()) == 20
    assert runs["red"] >= 1 and runs["yellow"] >= 1 and "dim" not in runs


def test_grouped_table_pass_rate_matches_formula():
    result = SuiteResult(
        results=[
            _scenario("a", [_ok()], tags=["Category:x"]),
            _scenario("b", [_bad()], tags=["Category:x"]),
            _scenario(
                "c",
                error=TestCaseError(message="m", exception_type="E"),
                tags=["Category:x"],
            ),
        ],
        duration_ms=1,
    )
    console = Console(record=True, width=100, force_terminal=False)
    result.print_report(console, group_by="Category")
    assert "50.0%" in console.export_text()


def test_markup_like_text_is_literal():
    r = SuiteResult(
        results=[_scenario("[/INST]", [_bad("[bold]x[/INST]")])], duration_ms=1
    )
    assert "[bold]x[/INST]" in _report(r)


def test_show_traces_defaults_to_failed():
    r = _suite_result()
    assert _report(r) == _report(r, show_traces="failed")


def test_message_starting_with_newline_shows_first_nonblank_line():
    r = SuiteResult(results=[_scenario("s", [_bad("\nExpected X")])], duration_ms=1)
    line = next(ln for ln in _report(r).splitlines() if ln.lstrip().startswith("✗"))
    assert "Expected X" in line


def test_print_report_group_by_matches_grouped_rich_output():
    r = SuiteResult(
        results=[_scenario("a", [_bad()], tags=["Category:x"])],
        duration_ms=1,
        recommendation="Fix it.",
    )
    via_print = _report(r, group_by="Category")
    console = Console(record=True, width=100, force_terminal=False)
    console.print(r.group_by("Category"))
    assert via_print == console.export_text()
    assert via_print.index("Category") < via_print.index("Fix it.")


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
async def test_hostile_output_is_inert_and_never_loses_results(encoding):
    evil = "\x1b]0;PWNED\x07 \x1b[2J \x9b2J \ud800 🐢"
    suite = Suite(name="s", target=lambda inputs: evil)
    suite.append(
        Scenario(evil)
        .interact("q")
        .check(Equals(expected_value="zz", target_key="trace.last.outputs"))
    )
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    console = Console(file=stream, width=100)

    result = await suite.run(console=console)
    result.print_report(console, show_traces="all")
    console.print(result)

    stream.flush()
    out = stream.buffer.getvalue().decode(encoding)
    assert result.failed_count == 1
    assert "\x1b" not in out and "\x9b" not in out
    assert "\\x1b]0;PWNED" in out and "\\ud800" in out
    assert "Summary" in out


async def test_unrenderable_trace_does_not_lose_results():
    class Broken(Trace[Any, Any], frozen=True):
        def __rich_console__(self, console, options):
            raise RuntimeError("boom")

    suite = Suite(name="s", target=lambda inputs: inputs)
    suite.append(Scenario("a", trace_type=Broken).interact("q"))
    buffer = io.StringIO()
    console = Console(file=buffer, width=100)

    result = await suite.run(console=console, show_traces="all")
    result.print_report(console, show_traces="all")

    assert result.passed_count == 1
    assert buffer.getvalue().count("Summary") == 2


def test_capped_errors_section_stays_visible(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GISKARD_CHECKS_MAX_REPORTED_FAILURES", "1")
    out = _report(_suite_result())
    assert "Failures  1" in out
    assert "Errors  showing 0 of 1" in out


@pytest.mark.parametrize(
    ("passed", "failed", "text"),
    [(9999, 1, "99.9%"), (10000, 0, "100.0%"), (1, 1, "50.0%"), (0, 0, "—")],
)
def test_rate_text_is_100_only_without_failures(passed: int, failed: int, text: str):
    assert GroupStats(passed=passed, failed=failed).rate_text == text


def _plain(renderable: Any) -> str:
    console = Console(record=True, width=100, force_terminal=False)
    renderable.print_report(console)
    return console.export_text()


def test_reason_reads_scenario_status_once(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = _scenario("late failure", [_ok(), _ok(), _bad("mismatch")])
    # Each status lookup scans the checks. Count lookups instead of timing the report.
    status = PropertyMock(return_value=scenario.status)
    monkeypatch.setattr(type(scenario), "status", status)

    assert scenario.reason == ("Eq", "mismatch")
    status.assert_called_once()


def test_reason_skips_empty_skip_messages() -> None:
    scenario = _scenario(
        "skipped", [CheckResult.skip(), CheckResult.skip(message="no context")]
    )
    assert scenario.reason == ("check", "no context")


def test_standalone_scenario_lists_every_check_and_the_trace():
    scenario = _scenario("one", [_ok("tone"), _bad("why", "grounded")])
    scenario = scenario.model_copy(update={"multiple_runs": 3, "runs_executed": 2})
    out = _plain(scenario)
    assert "✗ one  5ms  runs: 2/3" in out
    assert "✗ grounded" in out and "why" in out
    assert "✓ tone" in out
    assert "Interaction 1" in out
    # the suite report keeps only what failed
    assert "✓ tone" not in _report(
        SuiteResult(results=[scenario], duration_ms=1), show_traces="none"
    )


def test_standalone_passed_scenario_still_shows_checks_and_trace():
    out = _plain(_scenario("fine", [_ok("tone"), _ok("language")]))
    assert "✓ tone · ✓ language" in out
    assert "runs:" not in out
    assert "Interaction 1" in out


def test_standalone_test_case_and_check_share_the_scenario_layout():
    step = TestCaseResult(results=[_bad("why", "grounded")], duration_ms=1)
    assert _plain(step).split() == _plain(step.results[0]).split()
    assert "no checks" in _plain(TestCaseResult(results=[], duration_ms=1))


def test_print_report_sanitizes_a_single_result():
    out = _plain(_bad("evil\x1b]0;title\x07"))
    assert "\x1b" not in out and "\x07" not in out


def test_narrow_summary_wraps_counts_instead_of_truncating():
    console = Console(record=True, width=80, force_terminal=False)
    _suite_result().print_report(console, group_by="Category")
    text = console.export_text()
    assert "…" not in text.split("BY CATEGORY")[1]
    summary = " ".join(text.split("Summary")[1].split())
    for part in ("pass rate", "50.0%", "1 passed", "1 failed", "1 errored", "skipped"):
        assert part in summary
