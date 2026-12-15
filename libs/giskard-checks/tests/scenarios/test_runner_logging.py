"""Opt-in progress logging in the scenario runner (issue #2421).

The runner emits INFO-level progress via ``logging.getLogger("giskard")``,
so callers can surface per-step progress in CI, scripts, and notebooks
without the rich progress bar. It stays silent by default.
"""

import logging
from typing import Any

import pytest
from giskard.checks import CheckResult, Equals, Scenario, Suite, from_fn


def _identity(inputs: Any) -> Any:
    return inputs


def _demo_suite() -> Suite[Any, Any]:
    suite = Suite(name="demo", target=_identity)
    suite.append(
        Scenario("pass_case")
        .interact("hello")
        .checks(
            Equals(name="greeting", expected_value="hello"),
            Equals(expected_value="hello"),
        )
    )
    suite.append(
        Scenario("fail_case")
        .interact("hello")
        .checks(Equals(name="exact", expected_value="nope"))
        .interact("later")
        .checks(Equals(expected_value="later"))
    )
    suite.append(
        Scenario("error_case")
        .interact("hello")
        .checks(from_fn(lambda trace: CheckResult.error(message="boom"), name="boom"))
    )
    suite.append(
        Scenario("skip_case")
        .interact("a")
        .checks(
            from_fn(
                lambda trace: CheckResult.skip(message="precondition not met"),
                name="precondition",
            )
        )
        .interact("b")
        .checks(Equals(expected_value="b"))
    )
    return suite


@pytest.mark.asyncio
async def test_runner_logs_step_progress_at_info(caplog):
    """At INFO, each executed step logs its scenario, coordinates, and real status."""
    with caplog.at_level(logging.INFO, logger="giskard"):
        result = await _demo_suite().run(verbose=False)

    assert [step.status.value for step in result.results[0].steps] == ["pass"]
    assert [step.status.value for step in result.results[1].steps] == ["fail", "skip"]
    assert [step.status.value for step in result.results[2].steps] == ["error"]
    assert [step.status.value for step in result.results[3].steps] == ["skip", "pass"]

    messages = [r.getMessage() for r in caplog.records if r.name == "giskard"]
    assert messages == [
        "Scenario 'pass_case': running step 1/1 (checks: greeting, equals)",
        "Scenario 'pass_case': step 1/1 passed",
        "Scenario 'fail_case': running step 1/2 (checks: exact)",
        "Scenario 'fail_case': step 1/2 failed",
        "Scenario 'error_case': running step 1/1 (checks: boom)",
        "Scenario 'error_case': step 1/1 errored",
        "Scenario 'skip_case': running step 1/2 (checks: precondition)",
        "Scenario 'skip_case': step 1/2 skipped",
        "Scenario 'skip_case': running step 2/2 (checks: equals)",
        "Scenario 'skip_case': step 2/2 passed",
    ]


@pytest.mark.asyncio
async def test_runner_quiet_by_default(caplog):
    """At the default level the runner emits no INFO progress logs."""
    caplog.set_level(logging.WARNING, logger="giskard")

    await _demo_suite().run(verbose=False)

    progress_logs = [
        r for r in caplog.records if r.name == "giskard" and r.levelno < logging.WARNING
    ]
    assert progress_logs == []
