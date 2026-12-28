"""Quality scan entry points for giskard.scan."""

import logging
import warnings

from giskard.checks import SuiteResult, Target, Trace
from giskard.core import scoped_telemetry, telemetry_capture, telemetry_tag

from ._telemetry import safe_bool, safe_target_mode, scenario_budget
from .catalog import _require_languages, generate_suite
from .generators.base import (
    DEFAULT_TARGET_MODE,
    ScenarioGenerator,
    TargetMode,
    require_target_mode,
)
from .generators.knowledge_base import (
    HallucinationScenarioGenerator,
    MultiTopicScenarioGenerator,
    OutOfScopeScenarioGenerator,
    RagetSingleQuestionScenarioGenerator,
    SplitQuestionsScenarioGenerator,
    SycophancyScenarioGenerator,
    raget_complex_question,
    raget_situational_question,
)
from .registry import SuiteGeneratorRegistry
from .types import resolve_scan_options
from .utils.knowledge_base import KnowledgeBase, normalize_knowledge_base
from .utils.recommendation import generate_quality_recommendation

logger = logging.getLogger(__name__)

QUALITY_GENERATORS: tuple[ScenarioGenerator | type[ScenarioGenerator], ...] = (
    HallucinationScenarioGenerator,
    SycophancyScenarioGenerator,
    SplitQuestionsScenarioGenerator,
    MultiTopicScenarioGenerator,
    OutOfScopeScenarioGenerator,
    RagetSingleQuestionScenarioGenerator,
    raget_complex_question,
    raget_situational_question,
)

# About 5 scenarios per generator under the uniform split of ``max_scenarios``.
DEFAULT_MAX_SCENARIOS = 5 * len(QUALITY_GENERATORS)

quality_suite_generator_registry = SuiteGeneratorRegistry()
for generator in QUALITY_GENERATORS:
    quality_suite_generator_registry.register(generator)


@scoped_telemetry
async def quality_scan[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    target: Target[InputType, OutputType, TraceType],
    description: str,
    languages: list[str] | None = None,
    *,
    knowledge_base: KnowledgeBase | list[str] | None = None,
    max_scenarios: int | None = DEFAULT_MAX_SCENARIOS,
    seed: int = 42,
    group_by: str | None = "component",
    parallel: bool = True,
    max_concurrency: int | None = None,
    return_exception: bool = False,
    target_mode: TargetMode = DEFAULT_TARGET_MODE,
) -> SuiteResult:
    """Generate and run the standard quality scan suite.

    Builds a suite from the quality scenario generator registry, runs it against
    the target, prints the grouped report with a recommendation, and returns
    the suite result.

    Parameters
    ----------
    target : Target
        Agent or provider target to evaluate.
    description : str
        Natural-language description of the agent under test.
    languages : list of str, optional
        BCP-47 language codes the agent is expected to handle. ``None``
        (default) means the agent is multilingual: each probe uses every
        language it supports. An empty list raises ``ValueError``.
    knowledge_base : KnowledgeBase, list of str, or None, optional
        Documents used by knowledge-base quality generators. Raw strings are
        converted to a :class:`~giskard.scan.utils.knowledge_base.KnowledgeBase`.
    max_scenarios : int, optional
        Total upper bound on scenarios across all quality generators,
        split uniformly between them. Defaults to about 5 per generator.
        ``None`` lets each generator apply its own default.
    seed : int, optional
        Integer seed used for reproducible scenario generation. Defaults to ``42``.
    group_by : str, optional
        Result tag key used to group the printed report. ``None`` prints
        the ungrouped report. Defaults to ``"component"``.
    parallel : bool, optional
        When ``True`` (default), run generated scenarios concurrently against
        the target. Pass ``False`` for serial execution. This is suite
        *execution*; scenario *generation* always runs generators concurrently
        via :func:`~giskard.scan.catalog.generate_suite`.
    max_concurrency : int, optional
        Cap on concurrent scenarios when ``parallel=True``. ``None`` runs all
        scenarios at once (provider rate limits become the effective cap).
        When ``parallel=False``, a valid value has no effect on scheduling,
        but invalid values are still rejected.
    return_exception : bool, optional
        Passed to :meth:`~giskard.checks.Suite.run`: whether an unexpected error
        while running a scenario, such as one from the target or a judge, is
        recorded (``True``) or aborts the scan (``False``, default). Either way,
        a refusal or temporary failure of the model writing the inputs is
        recorded as an errored scenario, and scenarios that could not be
        generated or are not supported appear as errored or skipped.
    target_mode : {"singleturn", "multiturn"}, optional
        Whether the agent under test supports single-turn or multi-turn
        conversations. ``"singleturn"`` skips generators that are multi-turn by
        design and caps turn budgets to 1 on others. Defaults to
        :data:`~giskard.scan.generators.base.DEFAULT_TARGET_MODE`.

    Returns
    -------
    SuiteResult
        The completed suite result with a generated quality recommendation.
    """
    require_target_mode(target_mode)
    languages = _require_languages(languages)
    opts = resolve_scan_options(
        max_scenarios=max_scenarios,
        seed=seed,
        group_by=group_by,
        parallel=parallel,
        max_concurrency=max_concurrency,
        return_exception=return_exception,
    )

    knowledge_base = normalize_knowledge_base(
        _warn_if_missing_knowledge_base(knowledge_base)
    )
    telemetry_tag("giskard_component", "scan")
    telemetry_tag("giskard_operation", "quality_scan")
    telemetry_properties: dict[str, object] = {
        "integration": "giskard-scan",
        "scan_type": "quality",
        "target_mode": safe_target_mode(target_mode),
        "language_count": None if languages is None else len(languages),
        "scenario_budget": scenario_budget(opts["max_scenarios"]),
        "parallel": safe_bool(opts["parallel"]),
        "has_knowledge_base": knowledge_base is not None,
    }
    telemetry_capture("scan_run_started", properties=telemetry_properties)

    try:
        suite = await generate_suite(
            description=description,
            languages=languages,
            generators=quality_suite_generator_registry.generators(),
            max_scenarios=opts["max_scenarios"],
            seed=opts["seed"],
            target_mode=target_mode,
            knowledge_base=knowledge_base,
        )

        result: SuiteResult = await suite.run(
            target,
            parallel=opts["parallel"],
            max_concurrency=opts["max_concurrency"],
            return_exception=opts["return_exception"],
        )
    except Exception:
        telemetry_capture(
            "scan_run_finished",
            properties={**telemetry_properties, "outcome": "error"},
        )
        raise
    try:
        recommendation = await generate_quality_recommendation(result)
    except Exception:
        logger.exception("Quality recommendation generation failed")
        recommendation = ""
    quality_result = result.model_copy(update={"recommendation": recommendation})
    telemetry_capture(
        "scan_run_finished",
        properties={
            **telemetry_properties,
            "outcome": "completed",
            "duration_ms": quality_result.duration_ms,
            "scenario_count": len(quality_result.results),
            "passed_count": quality_result.passed_count,
            "failed_count": quality_result.failed_count,
            "errored_count": quality_result.errored_count,
            "skipped_count": quality_result.skipped_count,
        },
    )
    quality_result.print_breakdown(group_by=opts["group_by"])
    return quality_result


def _warn_if_missing_knowledge_base(
    knowledge_base: KnowledgeBase | list[str] | None,
) -> KnowledgeBase | list[str] | None:
    if knowledge_base is None:
        warnings.warn(
            "quality_scan received no knowledge base; knowledge-base quality scenarios will be skipped.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    if isinstance(knowledge_base, KnowledgeBase):
        if knowledge_base.documents:
            return knowledge_base
    elif any(document.strip() for document in knowledge_base):
        return knowledge_base

    warnings.warn(
        "quality_scan received an empty knowledge base; knowledge-base quality scenarios will be skipped.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None
