from asyncio import TaskGroup
from collections.abc import Iterator, Sequence
from typing import Any, Unpack

import numpy as np
from giskard.agents import WorkflowError
from giskard.checks import Scenario, Suite, Trace

from .generators.base import (
    DEFAULT_TARGET_MODE,
    AgentUnderTest,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
    _normalize_agent,
    require_target_mode,
)
from .registry import _normalize_generator
from .utils.knowledge_base import KnowledgeBase, normalize_knowledge_base


def _leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _leaves(child)
    else:
        yield error


def _single_cause(group: BaseExceptionGroup[BaseException]) -> BaseException | None:
    """The first error of ``group`` if all of them share one root cause type."""
    errors: list[BaseException] = []
    for error in _leaves(group):
        # The workflow wrapper hides the provider error the caller has to fix.
        if isinstance(error, WorkflowError) and error.__cause__ is not None:
            error = error.__cause__
        errors.append(error)
    roots: set[type[BaseException]] = set()
    for error in errors:
        while error.__cause__ is not None:
            error = error.__cause__
        roots.add(type(error))
    return errors[0] if len(roots) == 1 else None


async def _generate_scenarios(
    context: ScenarioContext,
    generators: list[ScenarioGenerator],
    max_scenarios: int | None = None,
    seed: int = 42,
    target_mode: TargetMode = DEFAULT_TARGET_MODE,
) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
    rng = np.random.default_rng(seed)

    # Split the optional budget before spawning so child seeds stay stable: a
    # shared rng would be drawn from in scheduling-dependent order under
    # TaskGroup, breaking reproducibility despite the seed.
    enabled = [generator.is_enabled(context) for generator in generators]
    budgeted = sum(enabled)
    if max_scenarios is not None and budgeted:
        shares = iter(rng.multinomial(max_scenarios, np.ones(budgeted) / budgeted))
        counts = [int(next(shares)) if on else 0 for on in enabled]
    else:
        counts = [None] * len(generators)
    child_rngs = rng.spawn(len(generators))

    tasks = []
    try:
        async with TaskGroup() as task_group:
            for generator, n, child_rng in zip(generators, counts, child_rngs):
                tasks.append(
                    task_group.create_task(
                        generator.generate_scenario(
                            context,
                            max_scenarios=n,
                            rng=child_rng,
                            target_mode=target_mode,
                        )
                    )
                )
    except BaseExceptionGroup as group:
        error = _single_cause(group)
        if error is None:
            raise
        raise error from error.__cause__

    return [scenario for task in tasks for scenario in task.result()]


def _require_languages(languages: list[str] | None) -> list[str] | None:
    """Reject an explicit empty language list; ``None`` means multilingual."""
    if languages is not None and len(languages) == 0:
        raise ValueError(
            "languages must be a non-empty list of BCP-47 codes, or omitted "
            "so each probe uses every language it supports"
        )
    return languages


async def generate_suite(
    description: str,
    languages: list[str] | None = None,
    generators: Sequence[ScenarioGenerator | type[ScenarioGenerator]] | None = None,
    max_scenarios: int | None = None,
    seed: int = 42,
    target_mode: TargetMode = DEFAULT_TARGET_MODE,
    knowledge_base: KnowledgeBase | list[str] | None = None,
    **agent: Unpack[AgentUnderTest],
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

    Args:
        description: Natural-language description of the agent under test.
        languages: BCP-47 language codes the agent is expected to handle.
            ``None`` (default) means the agent is multilingual: each probe
            uses every language it supports. An empty list raises
            ``ValueError``.
        generators: Sequence of generator instances or classes to use.
        max_scenarios: Total upper bound on scenarios across all generators.
            None lets each generator apply its own default.
        seed: Integer seed for the top-level RNG, ensuring reproducibility
            across runs with the same arguments. Child RNGs are spawned before
            concurrent generation so results stay stable under TaskGroup
            scheduling.
        target_mode: Whether the agent under test supports single-turn or
            multi-turn conversations. ``"singleturn"`` skips generators that
            are multi-turn by design and caps turn budgets to 1 on others.
            Defaults to :data:`~giskard.scan.generators.base.DEFAULT_TARGET_MODE`.
        knowledge_base: Optional documents forwarded via the context to
            generators that use knowledge-base context. Raw strings are
            normalized to a :class:`KnowledgeBase`.
        **agent: Facts about the agent under test
            (:class:`~giskard.scan.generators.base.AgentUnderTest`),
            passed as keywords such as ``agent_name="Acme Assistant"`` or
            ``session_isolation=True``. Omitted keys stay at their defaults.
            ``session_isolation`` defaults to false and does not isolate
            sessions.

    Returns:
        A Suite containing all generated scenarios, ready for execution.
    """
    if max_scenarios is not None and max_scenarios < 0:
        raise ValueError(f"max_scenarios must be non-negative, got {max_scenarios}")
    require_target_mode(target_mode)
    languages = _require_languages(languages)
    if generators is None:
        raise TypeError(
            "generate_suite() missing 1 required positional argument: 'generators'"
        )

    context = ScenarioContext(
        description=description,
        languages=languages,
        # generate_suite is public and accepts raw list[str]; normalize once here
        # so every generator receives a KnowledgeBase | None, never list[str].
        knowledge_base=normalize_knowledge_base(knowledge_base),
        agent=_normalize_agent(agent),
    )
    resolved = [_normalize_generator(g) for g in generators]
    scenarios = await _generate_scenarios(
        context, resolved, max_scenarios, seed, target_mode=target_mode
    )
    return Suite(name="Scenarios", scenarios=scenarios)
