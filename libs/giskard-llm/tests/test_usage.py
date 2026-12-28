"""Unit tests for the context-scoped usage collector."""

from giskard.llm.types import Usage
from giskard.llm.usage import collect_usage, record_usage


def test_record_usage_outside_a_scope_is_a_noop():
    record_usage(Usage(input_tokens=1, output_tokens=2, total_tokens=3))


def test_collect_usage_sums_reported_usage():
    with collect_usage() as collector:
        record_usage(Usage(input_tokens=10, output_tokens=5, total_tokens=15))
        record_usage(Usage(input_tokens=2, output_tokens=3, total_tokens=5))

    assert collector.snapshot() == Usage(
        input_tokens=12, output_tokens=8, total_tokens=20
    )


def test_collect_usage_ignores_missing_usage():
    with collect_usage() as collector:
        record_usage(None)

    assert collector.snapshot() == Usage(
        input_tokens=0, output_tokens=0, total_tokens=0
    )


def test_collect_usage_restores_the_enclosing_scope():
    with collect_usage() as outer:
        record_usage(Usage(input_tokens=1, total_tokens=1))
        with collect_usage() as inner:
            record_usage(Usage(input_tokens=2, total_tokens=2))
        assert inner.snapshot().total_tokens == 2
        record_usage(Usage(input_tokens=4, total_tokens=4))

    assert outer.snapshot().total_tokens == 5
