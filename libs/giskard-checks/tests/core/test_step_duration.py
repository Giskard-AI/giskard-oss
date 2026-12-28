import time

from giskard.checks import Equals, Scenario


async def test_input_generation_failure_duration_excludes_earlier_steps(monkeypatch):
    now = 0.0
    monkeypatch.setattr(time, "perf_counter", lambda: now)

    def slow_output(inputs):
        nonlocal now
        now += 5.0
        return "ok"

    def failing_input():
        nonlocal now
        now += 0.25
        raise RuntimeError("boom")

    result = await (
        Scenario("timing")
        .interact("first", slow_output)
        .check(Equals(expected_value="ok"))
        .interact(failing_input, "unused")
        .run(return_exception=True)
    )

    assert result.steps[1].duration_ms == 250
