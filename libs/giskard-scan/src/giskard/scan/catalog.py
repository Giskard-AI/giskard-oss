"""Suite generation from scenario generators."""

import logging
import sys
from asyncio import TaskGroup
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from giskard.checks import Scenario, Suite, Trace
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)

from .generators.base import (
    DEFAULT_TARGET_MODE,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
)
from .registry import _normalize_generator
from .utils.knowledge_base import KnowledgeBase, normalize_knowledge_base

logger = logging.getLogger(__name__)


def _is_stdout_tty() -> bool:
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(callable(isatty) and isatty())


def _tty_console() -> Console:
    return Console(file=sys.stdout, force_terminal=True, legacy_windows=False)


def _report_scan_phase(
    scan_logger: logging.Logger,
    scan_name: str,
    phase: Literal["generating", "running"],
    *,
    verbose: bool,
    scenarios: int = 0,
) -> None:
    if not verbose:
        return
    if _is_stdout_tty():
        message = (
            "Generating suite …"
            if phase == "generating"
            else f"Running suite ({scenarios} scenarios) …"
        )
        _tty_console().print(message)
        return
    if phase == "generating":
        scan_logger.info("%s: phase=generating", scan_name)
    else:
        scan_logger.info("%s: phase=running scenarios=%d", scan_name, scenarios)


class _GenerationReporter:
    """Report concurrent generator progress to a Rich bar (TTY) or INFO logs."""

    def __init__(
        self,
        total: int,
        max_scenarios: int | None,
        *,
        verbose: bool,
    ) -> None:
        self._total = total
        self._max_scenarios = max_scenarios
        self._verbose = verbose
        self._is_tty = verbose and _is_stdout_tty()
        self._completed = 0
        self._console: Console | None = None
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None

    def __enter__(self) -> "_GenerationReporter":
        if not self._verbose:
            return self
        if self._is_tty:
            self._console = _tty_console()
            if self._total > 0:
                self._progress = Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeElapsedColumn(),
                    console=self._console,
                )
                self._progress.start()
                self._task_id = self._progress.add_task(
                    "Generating suite", total=self._total
                )
        else:
            logger.info(
                "generate_suite: start generators=%d max_scenarios=%s",
                self._total,
                self._max_scenarios,
            )
        return self

    def __exit__(self, *_: object) -> None:
        if self._progress is not None:
            self._progress.stop()

    def record_done(self, generator_name: str, scenario_count: int) -> None:
        self._completed += 1
        if not self._verbose:
            return
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                completed=self._completed,
                description=(
                    f"Generating suite [{self._completed}/{self._total}] "
                    f"{escape(generator_name)}"
                ),
                refresh=True,
            )
        elif not self._is_tty:
            logger.info(
                "generate_suite: done generator=%s scenarios=%d",
                generator_name,
                scenario_count,
            )

    def record_error(self, generator_name: str, exc: Exception) -> None:
        if not self._verbose:
            return
        if self._progress is not None and self._task_id is not None:
            self._progress.update(
                self._task_id,
                description=(
                    f"Generating suite [{self._completed}/{self._total}] "
                    f"{escape(generator_name)} (failed: {escape(type(exc).__name__)})"
                ),
                refresh=True,
            )
        elif not self._is_tty:
            logger.info(
                "generate_suite: failed generator=%s error=%s",
                generator_name,
                type(exc).__name__,
            )

    def record_finished(self, total_scenarios: int) -> None:
        if not self._verbose:
            return
        if self._console is not None:
            self._console.print(f"Generated {total_scenarios} scenarios.")
        elif not self._is_tty:
            logger.info(
                "generate_suite: finished total_scenarios=%d",
                total_scenarios,
            )


async def _run_generator(
    generator: ScenarioGenerator,
    *,
    context: ScenarioContext,
    max_scenarios: int | None,
    rng: np.random.Generator,
    target_mode: TargetMode,
    reporter: _GenerationReporter,
) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
    generator_name = type(generator).__name__
    try:
        scenarios = await generator.generate_scenario(
            context,
            max_scenarios=max_scenarios,
            rng=rng,
            target_mode=target_mode,
        )
    except Exception as exc:
        reporter.record_error(generator_name, exc)
        raise
    reporter.record_done(generator_name, len(scenarios))
    return scenarios


async def _generate_scenarios(
    context: ScenarioContext,
    generators: list[ScenarioGenerator],
    max_scenarios: int | None = None,
    seed: int = 42,
    target_mode: TargetMode = DEFAULT_TARGET_MODE,
    verbose: bool = True,
) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
    rng = np.random.default_rng(seed)

    # Split the optional budget before spawning so child seeds stay stable: a
    # shared rng would be drawn from in scheduling-dependent order under
    # TaskGroup, breaking reproducibility despite the seed.
    if max_scenarios is not None and len(generators) > 0:
        counts = [
            int(n)
            for n in rng.multinomial(
                max_scenarios, np.ones(len(generators)) / len(generators)
            )
        ]
    else:
        counts = [None] * len(generators)
    child_rngs = rng.spawn(len(generators))

    with _GenerationReporter(
        len(generators), max_scenarios, verbose=verbose
    ) as reporter:
        try:
            async with TaskGroup() as task_group:
                tasks = [
                    task_group.create_task(
                        _run_generator(
                            generator,
                            context=context,
                            max_scenarios=n,
                            rng=child_rng,
                            target_mode=target_mode,
                            reporter=reporter,
                        )
                    )
                    for generator, n, child_rng in zip(generators, counts, child_rngs)
                ]
        except ExceptionGroup as exc_group:
            if len(exc_group.exceptions) == 1:
                raise exc_group.exceptions[0]
            raise

    scenarios = [scenario for task in tasks for scenario in task.result()]
    reporter.record_finished(len(scenarios))
    return scenarios


async def generate_suite(
    description: str,
    languages: list[str],
    generators: Sequence[ScenarioGenerator | type[ScenarioGenerator]],
    max_scenarios: int | None = None,
    seed: int = 42,
    target_mode: TargetMode = DEFAULT_TARGET_MODE,
    knowledge_base: KnowledgeBase | list[str] | None = None,
    verbose: bool = True,
) -> Suite[Any, Any]:
    """Generate a test suite by running the supplied generators.

    Resolves generator classes or instances, builds one run-wide
    :class:`ScenarioContext`, distributes the optional scenario budget, runs
    generators concurrently (always — there is no serial generation flag),
    and wraps the results in a named Suite.

    Concurrency here is *generation* only. Whether scenarios later run against
    a target in parallel is controlled by
    :meth:`~giskard.checks.scenarios.suite.Suite.run`'s ``parallel`` argument
    (or by scan helpers that pass it through).

    Parameters
    ----------
    description : str
        Natural-language description of the agent under test.
    languages : list[str]
        BCP-47 language codes the agent is expected to handle.
    generators : Sequence[ScenarioGenerator | type[ScenarioGenerator]]
        Sequence of generator instances or classes to use.
    max_scenarios : int | None, optional
        Total upper bound on scenarios across all generators. ``None`` lets
        each generator apply its own default.
    seed : int, optional
        Integer seed for the top-level RNG, ensuring reproducibility across
        runs with the same arguments. Child RNGs are spawned before concurrent
        generation so results stay stable under TaskGroup scheduling. Defaults
        to ``42``.
    target_mode : {"singleturn", "multiturn"}, optional
        Whether the agent under test supports single-turn or multi-turn
        conversations. ``"singleturn"`` skips generators that are multi-turn by
        design and caps turn budgets to 1 on others. Defaults to
        :data:`~giskard.scan.generators.base.DEFAULT_TARGET_MODE`.
    knowledge_base : KnowledgeBase | list[str] | None, optional
        Optional documents forwarded via the context to generators that use
        knowledge-base context. Raw strings are normalized to a
        :class:`KnowledgeBase`.
    verbose : bool, optional
        When ``True`` (default), show Rich generation progress on an
        interactive terminal or emit ``INFO`` progress logs when standard
        output is not a terminal. When ``False``, emit no progress output.

    Returns
    -------
    Suite
        A Suite containing all generated scenarios, ready for execution.
    """
    if max_scenarios is not None and max_scenarios < 0:
        raise ValueError(f"max_scenarios must be non-negative, got {max_scenarios}")

    context = ScenarioContext(
        description=description,
        languages=languages,
        # generate_suite is public and accepts raw list[str]; normalize once here
        # so every generator receives a KnowledgeBase | None, never list[str].
        knowledge_base=normalize_knowledge_base(knowledge_base),
    )
    resolved = [_normalize_generator(g) for g in generators]
    scenarios = await _generate_scenarios(
        context,
        resolved,
        max_scenarios,
        seed,
        target_mode=target_mode,
        verbose=verbose,
    )
    return Suite(name="Scenarios", scenarios=scenarios)
