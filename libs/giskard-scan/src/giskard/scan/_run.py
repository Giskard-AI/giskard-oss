"""In-process scan run shared by a quality scan and a vulnerability scan."""

from collections.abc import Awaitable, Callable, Mapping, Sequence

from giskard.checks import SuiteResult, Target, Trace
from giskard.core import telemetry_capture, telemetry_tag

from ._telemetry import safe_bool, safe_target_mode, scenario_budget
from .catalog import generate_suite
from .generators.base import ScenarioGenerator, TargetMode
from .types import ResolvedSharedScanOptions
from .utils.knowledge_base import KnowledgeBase

type ResultHook = Callable[[SuiteResult], Awaitable[SuiteResult]]

# Keys this module writes. Caller extras are added around them and cannot replace them.
_OWNED_PROPERTY_KEYS = frozenset(
    {
        "integration",
        "scan_type",
        "target_mode",
        "language_count",
        "scenario_budget",
        "parallel",
        "outcome",
        "duration_ms",
        "scenario_count",
        "passed_count",
        "failed_count",
        "errored_count",
        "skipped_count",
    }
)


def _telemetry_properties(
    *,
    scan_type: str,
    target_mode: TargetMode,
    languages: list[str],
    opts: ResolvedSharedScanOptions,
    extra_properties: Mapping[str, object] | None,
) -> dict[str, object]:
    properties: dict[str, object] = {
        "integration": "giskard-scan",
        "scan_type": scan_type,
        "target_mode": safe_target_mode(target_mode),
        "language_count": len(languages),
        "scenario_budget": scenario_budget(opts["max_scenarios"]),
        "parallel": safe_bool(opts["parallel"]),
    }
    if extra_properties is not None:
        for key, value in extra_properties.items():
            if key not in _OWNED_PROPERTY_KEYS:
                properties[key] = value
    return properties


def _finished_properties(
    properties: Mapping[str, object], result: SuiteResult
) -> dict[str, object]:
    return {
        **properties,
        "outcome": "completed",
        "duration_ms": result.duration_ms,
        "scenario_count": len(result.results),
        "passed_count": result.passed_count,
        "failed_count": result.failed_count,
        "errored_count": result.errored_count,
        "skipped_count": result.skipped_count,
    }


async def run_scan[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    target: Target[InputType, OutputType, TraceType],
    description: str,
    languages: list[str],
    generators: Sequence[ScenarioGenerator | type[ScenarioGenerator]],
    *,
    operation: str,
    scan_type: str,
    opts: ResolvedSharedScanOptions,
    target_mode: TargetMode,
    extra_properties: Mapping[str, object] | None = None,
    knowledge_base: KnowledgeBase | None = None,
    after_run: ResultHook | None = None,
) -> SuiteResult:
    """Generate a suite, run it, record scan telemetry, and print the report.

    Called from inside the caller's telemetry scope. ``after_run``, when
    given, replaces the suite result after a successful run and before the
    completed event and the printed report. It is not called when suite
    generation or the suite run raises.
    """
    properties = _telemetry_properties(
        scan_type=scan_type,
        target_mode=target_mode,
        languages=languages,
        opts=opts,
        extra_properties=extra_properties,
    )
    telemetry_tag("giskard_component", "scan")
    telemetry_tag("giskard_operation", operation)
    telemetry_capture("scan_run_started", properties=properties)

    try:
        suite = await generate_suite(
            description=description,
            languages=languages,
            generators=generators,
            max_scenarios=opts["max_scenarios"],
            seed=opts["seed"],
            target_mode=target_mode,
            knowledge_base=knowledge_base,
        )
        result = await suite.run(
            target,
            parallel=opts["parallel"],
            max_concurrency=opts["max_concurrency"],
            return_exception=opts["return_exception"],
        )
    except Exception:
        telemetry_capture(
            "scan_run_finished",
            properties={**properties, "outcome": "error"},
        )
        raise

    if after_run is not None:
        result = await after_run(result)
    telemetry_capture(
        "scan_run_finished",
        properties=_finished_properties(properties, result),
    )
    result.print_report(group_by=opts["group_by"])
    return result
