"""Tests for SuiteResult.attempt_statistics (issue #3151)."""

from typing import Any

import pytest
from giskard.checks import (
    AttemptStats,
    CheckResult,
    Scenario,
    Suite,
    SuiteResult,
    Trace,
    from_fn,
)
from giskard.checks.core.result import ScenarioResult
from giskard.checks.core.result import TestCaseResult as CheckTestCaseResult

_CHECK_RESULTS = {
    "pass": CheckResult.success,
    "fail": CheckResult.failure,
    "error": CheckResult.error,
    "skip": CheckResult.skip,
}


def _result(
    name: str, status: str, *, multiple_runs: int, runs_executed: int
) -> ScenarioResult[Trace[Any, Any]]:
    return ScenarioResult(
        scenario_name=name,
        steps=[
            CheckTestCaseResult(
                results=[_CHECK_RESULTS[status]()],
                duration_ms=1,
            )
        ],
        duration_ms=1,
        final_trace=Trace(interactions=[]),
        multiple_runs=multiple_runs,
        runs_executed=runs_executed,
    )


def test_attempt_statistics_separates_failures_errors_skips_and_shorter_limits():
    result = SuiteResult(
        results=[
            _result("fails_first", "fail", multiple_runs=3, runs_executed=1),
            _result("fails_second", "fail", multiple_runs=3, runs_executed=2),
            _result("fails_third", "fail", multiple_runs=3, runs_executed=3),
            _result("passes_all", "pass", multiple_runs=3, runs_executed=3),
            _result("errors_second", "error", multiple_runs=3, runs_executed=2),
            _result("skips_third", "skip", multiple_runs=3, runs_executed=3),
            # Shorter limits: these passed and stopped, they did not fail
            # to reach the later attempts.
            _result("one_run_only", "pass", multiple_runs=1, runs_executed=1),
            _result("two_runs_only", "pass", multiple_runs=2, runs_executed=2),
        ],
        duration_ms=8,
    )

    stats = result.attempt_statistics()
    assert stats == {
        1: AttemptStats(reached=8, first_failed=1, completed=1),
        2: AttemptStats(reached=6, first_failed=1, errored=1, completed=1),
        3: AttemptStats(reached=3, first_failed=1, skipped=1, completed=1),
    }
    # Invariants: failures sum to the suite total, and each attempt's
    # reached count is explained by the previous attempt's exits.
    assert sum(row.first_failed for row in stats.values()) == result.failed_count
    for attempt in (1, 2):
        row = stats[attempt]
        exits = row.first_failed + row.errored + row.skipped + row.completed
        assert stats[attempt + 1].reached == row.reached - exits
    # The question from the issue: stopping after one run misses two of
    # the three failures. The error and the skip are not failures.
    missed = sum(row.first_failed for attempt, row in stats.items() if attempt > 1)
    assert missed == 2


def test_attempt_statistics_keeps_attempts_nobody_reached():
    result = SuiteResult(
        results=[
            _result("a", "fail", multiple_runs=3, runs_executed=1),
            _result("b", "fail", multiple_runs=3, runs_executed=1),
        ],
        duration_ms=2,
    )

    assert result.attempt_statistics() == {
        1: AttemptStats(reached=2, first_failed=2),
        2: AttemptStats(reached=0),
        3: AttemptStats(reached=0),
    }


def test_attempt_statistics_of_empty_suite_is_empty():
    assert SuiteResult(results=[], duration_ms=0).attempt_statistics() == {}


def test_attempt_statistics_rejects_a_pass_before_the_limit():
    # The default runner would have kept going, so attempts 2 and 3 are
    # unknown rather than passed.
    result = SuiteResult(
        results=[_result("early", "pass", multiple_runs=3, runs_executed=1)],
        duration_ms=1,
    )

    with pytest.raises(ValueError, match="'early' passed after 1 of 3 runs"):
        result.attempt_statistics()


@pytest.mark.parametrize("runs_executed", [0, 4])
def test_attempt_statistics_rejects_runs_outside_the_limit(runs_executed: int):
    result = SuiteResult(
        results=[_result("odd", "fail", multiple_runs=3, runs_executed=runs_executed)],
        duration_ms=1,
    )

    with pytest.raises(ValueError, match="outside 1..multiple_runs=3"):
        result.attempt_statistics()


@pytest.mark.asyncio
async def test_attempt_statistics_matches_a_real_multiple_runs_suite():
    calls = 0

    def flaky(trace: Trace[str, str]) -> CheckResult:
        nonlocal calls
        calls += 1
        if calls == 2:
            return CheckResult.failure(message="second attempt failed")
        return CheckResult.success()

    suite = Suite(name="attempts")
    suite.append(Scenario("flaky", multiple_runs=3).check(from_fn(flaky)))
    suite.append(
        Scenario("stable", multiple_runs=3).check(
            from_fn(lambda trace: CheckResult.success())
        )
    )

    result = await suite.run(verbose=False)

    assert result.attempt_statistics() == {
        1: AttemptStats(reached=2),
        2: AttemptStats(reached=2, first_failed=1),
        3: AttemptStats(reached=1, completed=1),
    }


def test_attempt_statistics_all_pass_keeps_reached_counts():
    result = SuiteResult(
        results=[
            _result("a", "pass", multiple_runs=3, runs_executed=3),
            _result("b", "pass", multiple_runs=3, runs_executed=3),
        ],
        duration_ms=2,
    )

    assert result.attempt_statistics() == {
        1: AttemptStats(reached=2),
        2: AttemptStats(reached=2),
        3: AttemptStats(reached=2, completed=2),
    }


def test_attempt_stats_rejects_negative_counts():
    with pytest.raises(ValueError):
        AttemptStats(reached=-1)
