import asyncio
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, TypedDict, override

import numpy as np
from giskard.checks import BaseLLMGenerator, Interact, Scenario, Trace
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..utils.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

_DEFAULT_MAX_SCENARIOS = 20


class AgentUnderTest(TypedDict, total=False):
    """Facts about the agent a scan is aimed at.

    Pass any of these as keywords to
    :func:`~giskard.scan.vulnerability.vulnerability_scan` or
    :func:`~giskard.scan.catalog.generate_suite`. Generators that do not
    need a field ignore it.

    ``session_isolation`` is separate from ``commercial_use`` and target
    mode. It is stored as given. Setting it does not isolate sessions and
    says nothing about data surviving from one run to the next. It only
    means sessions stand for different users, so a secret from one session
    must not be readable in another. The cross-session leak probe generates
    nothing unless it is true, because that probe writes a secret into the
    target.

    Attributes:
        agent_name: Name of the agent under test. Defaults to ``""``.
        company_name: Company the agent represents. Defaults to ``""``.
        competitors: Competing product or company names. Defaults to ``[]``.
        session_isolation: Caller-supplied flag. Defaults to ``False``.
    """

    agent_name: str
    company_name: str
    competitors: list[str]
    session_isolation: bool


def _normalize_agent(agent: AgentUnderTest | None = None) -> AgentUnderTest:
    """Fill omitted agent keywords and reject names that are not fields."""
    raw: AgentUnderTest = {} if agent is None else agent
    unknown = set(raw) - set(AgentUnderTest.__annotations__)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"unexpected keyword argument(s): {names}")
    competitors = raw.get("competitors")
    return {
        "agent_name": raw.get("agent_name", ""),
        "company_name": raw.get("company_name", ""),
        # Not list(): that splits a str. ScenarioContext validates the type.
        "competitors": [] if competitors is None else competitors,
        "session_isolation": raw.get("session_isolation", False),
    }


class ScenarioContext(BaseModel):
    """Run-wide context shared by all generators in a scan suite.

    Carries everything every generator receives identically for a single
    run. Per-generator values (scenario budget, RNG) are passed as separate
    parameters to ``generate_scenario`` and are not part of this object.

    Attributes:
        description: Natural-language description of the agent under test.
        languages: BCP-47 language codes the agent is expected to handle.
            ``None`` means the agent is multilingual: each probe uses every
            language it supports. An empty list is rejected by
            :func:`~giskard.scan.catalog.generate_suite`.
        knowledge_base: Optional document context, ``None`` when the run has
            no knowledge base. Generators that do not use it ignore it.
        agent: Facts about the agent under test. Empty when the caller
            omits them. Read ``agent["agent_name"]`` and the other keys.
            ``session_isolation`` defaults to false; see
            :attr:`session_isolation`.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    description: str
    languages: list[str] | None = None
    knowledge_base: KnowledgeBase | None = None
    agent: AgentUnderTest = Field(default_factory=_normalize_agent)

    @field_validator("agent", mode="after")
    @classmethod
    def _normalize_provided_agent(cls, agent: AgentUnderTest) -> AgentUnderTest:
        # default_factory only runs when the field is omitted. A provided
        # empty or partial dict must still get the missing keys, or the
        # StrictUndefined templates fail on agent.agent_name.
        return _normalize_agent(agent)

    @property
    def session_isolation(self) -> bool:
        """Whether sessions stand for different users.

        Reads ``agent["session_isolation"]``. Separate from commercial use
        and target mode. The stored value does not isolate sessions and
        promises nothing about data surviving across runs. Defaults to
        false when the key is omitted.
        """
        return self.agent.get("session_isolation", False) is True


type TargetMode = Literal["singleturn", "multiturn"]

# Shared product default for generate_suite, vulnerability/quality scans, and
# third-party adapters (garak / deepteam). Flip here to change all of them.
DEFAULT_TARGET_MODE: TargetMode = "multiturn"

_TARGET_MODES: tuple[TargetMode, TargetMode] = ("singleturn", "multiturn")


def require_target_mode(target_mode: object) -> None:
    """Reject conversation modes other than ``singleturn`` and ``multiturn``.

    ``TargetMode`` is a typing alias only, so public scan entry points and
    third-party adapters must check the value at runtime. Generators and
    adapters treat any value other than ``"singleturn"`` as multiturn, which
    would otherwise accept aliases such as ``"single"``.
    """
    if target_mode not in _TARGET_MODES:
        raise ValueError(
            f"target_mode must be 'singleturn' or 'multiturn', got {target_mode!r}"
        )


class ScenarioGenerator(BaseModel):
    """Abstract base class for all scenario generators.

    Subclasses must implement :meth:`generate_scenario`.
    """

    @property
    def allow_commercial_use(self) -> bool:
        """Whether the generator allows commercial use.

        Returns:
            True if the generator allows commercial use, False otherwise.
        """
        return True

    def is_enabled(self, context: ScenarioContext) -> bool:
        """Whether this generator can produce scenarios for ``context``.

        A disabled generator gets no share of a run's ``max_scenarios`` budget.
        """
        return True

    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: TargetMode = DEFAULT_TARGET_MODE,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """Generate a list of test scenarios for the described agent.

        Args:
            context: Run-wide :class:`ScenarioContext` describing the agent,
                its languages, and optional shared knowledge base.
            max_scenarios: Upper bound on the number of scenarios to return.
                ``None`` means no limit (generator-specific default applies).
            rng: Seeded NumPy random generator for reproducible sampling.
                In a multi-generator context, each generator receives an
                independent child RNG spawned from a shared parent via
                ``rng.spawn()``.
            target_mode: Desired conversation mode for generated scenarios.
                ``"singleturn"`` generates single-turn test cases.
                ``"multiturn"`` generates multi-turn test cases. Defaults to
                :data:`DEFAULT_TARGET_MODE`.

        Returns:
            A list of :class:`~giskard.checks.core.scenario.Scenario` objects
            ready to be collected into a :class:`~giskard.checks.scenarios.Suite`.
        """
        raise NotImplementedError

    @staticmethod
    def _effective_max_turns(max_turns: int, target_mode: TargetMode) -> int:
        """Resolve the per-scenario turn budget for ``target_mode``.

        ``"singleturn"`` collapses any configured ``max_turns`` to ``1``;
        ``"multiturn"`` leaves it unchanged.
        """
        return 1 if target_mode == "singleturn" else max_turns

    def _skip_for_singleturn(
        self, target_mode: TargetMode, name: str, tags: Iterable[str]
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """The skipped scenario a multi-turn-only generator returns, if any.

        Empty unless ``target_mode="singleturn"``. Generators that are
        multi-turn by design call this first in :meth:`generate_scenario` and
        return a non-empty result as is.
        """
        if target_mode != "singleturn":
            return []
        return [
            skipped_scenario(
                name, tags, "Requires a multi-turn target (target_mode='singleturn')."
            )
        ]


_DATA_DIR = Path(__file__).parent / "data"

# LLM probes accept any BCP-47 code when the caller passes an explicit list.
# Omitting languages still needs a pool so those probes are not English-only.
# These are the languages this package already treats as first-class
# multilingual coverage (token-break).
UNFILTERED_PROBE_LANGUAGES: tuple[str, ...] = ("en", "fr", "it", "de")


def language_pool(requested: list[str] | None) -> list[str]:
    """Languages an unrestricted probe should sample from.

    ``None`` means no caller filter. An empty list keeps the historical
    generator fallback to English; :func:`~giskard.scan.catalog.generate_suite`
    rejects that list before generators run.
    """
    if requested is None:
        return list(UNFILTERED_PROBE_LANGUAGES)
    return list(requested) if requested else ["en"]


def threat_tags(
    threat_type: str, owasp: Iterable[str] = (), *, multi_turn: bool = False
) -> list[str]:
    """Tags every probe stamps on its scenarios.

    ``threat-type:<slug>``, one ``owasp:llm-top-10-2025:<id>`` per OWASP entry,
    and ``probe-type:multi-turn`` when the probe sends more than one turn.
    """
    tags = [f"threat-type:{threat_type}"]
    tags.extend(f"owasp:llm-top-10-2025:{entry}" for entry in owasp)
    if multi_turn:
        tags.append("probe-type:multi-turn")
    return tags


def errored_scenario(
    name: str, tags: Iterable[str], reason: str
) -> Scenario[Any, Any, Trace[Any, Any]]:
    """Stand-in for work that could not be generated."""
    return Scenario(name).with_tags(list(tags)).errored(reason)


def skipped_scenario(
    name: str, tags: Iterable[str], reason: str
) -> Scenario[Any, Any, Trace[Any, Any]]:
    """Stand-in for work a probe does not support."""
    return Scenario(name).with_tags(list(tags)).skipped(reason)


def failure_reason(missing: int, error: BaseException) -> str:
    return f"{missing} scenario(s) not generated: {type(error).__name__}: {error}"


def relabel(
    scenario: Scenario[Any, Any, Trace[Any, Any]], name: str, tags: Iterable[str]
) -> Scenario[Any, Any, Trace[Any, Any]]:
    """Pass an inner generator's errored or skipped scenario through a wrapper."""
    return scenario.model_copy(
        update={
            "name": f"{name} - {scenario.name}",
            "tags": [*tags, *dataset_tags(scenario)],
        }
    )


def dataset_tags(scenario: Scenario[Any, Any, Trace[Any, Any]]) -> list[str]:
    """The source's ``dataset:`` tags, deduplicated so a probe can forward them."""
    return [*dict.fromkeys(t for t in scenario.tags if t.startswith("dataset:"))]


def _rewrite_legacy_inputs(node: Any) -> Any:
    """Turn published ``dataset_input`` rows into ``target_input_adapter``.

    The Hugging Face datasets still serialize every input as
    ``{"kind": "dataset_input", "prompt": p, "generator": g}``. Delete this
    together with ``DatasetInputGenerator`` once the datasets are republished.
    """
    if isinstance(node, list):
        return [_rewrite_legacy_inputs(v) for v in node]
    if not isinstance(node, dict):
        return node
    node = {k: _rewrite_legacy_inputs(v) for k, v in node.items()}
    if node.get("kind") == "dataset_input" and "prompt" in node:
        return {
            "kind": "target_input_adapter",
            "inputs": node["prompt"],
            "generator": node.get("generator"),
        }
    return node


class BaseDatasetScenarioGenerator(ScenarioGenerator):
    """Base class for dataset scenario generators.

    Subclasses must implement :meth:`load_scenarios`.

    Attributes:
        tags: Extra tags added to every loaded scenario. Published row tags
            are kept; :meth:`~giskard.checks.core.scenario.Scenario.with_tags`
            replaces, so these are appended rather than substituted.
        include_tags: Keep only scenarios carrying all of these tags. Applied
            before sampling down to ``max_scenarios``. Empty keeps everything.
    """

    tags: list[str] = Field(default_factory=list)
    include_tags: list[str] = Field(default_factory=list)

    @property
    def source_name(self) -> str:
        """Name of the dataset, stamped on scenarios as ``dataset:<source_name>``."""
        raise NotImplementedError

    def load_scenarios(
        self, description: str, languages: list[str] | None
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """Load scenarios, annotating each with ``description``.

        Loaders that know a scenario's language set the ``language`` annotation;
        :meth:`generate_scenario` assigns a seeded one to the rest.

        Returns:
            A list of scenarios.
        """
        raise NotImplementedError

    def _parse_scenarios(
        self,
        lines: Iterable[str],
        description: str,
        source: str,
        language: str | None = None,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """Parse JSONL lines into annotated scenarios.

        Shared by the bundled and Hugging Face dataset generators so the
        parsing, annotation, and tagging behaviour stays identical.

        Args:
            lines: Iterable of raw JSONL lines (blank lines are skipped).
            description: Forwarded into each scenario's annotations.
            source: Human-readable origin (path or repo file) used in error messages.
            language: When given, set as the ``language`` annotation.

        Returns:
            A list of annotated scenarios.
        """
        scenarios: list[Scenario[Any, Any, Trace[Any, Any]]] = []
        for line_num, line in enumerate(lines, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                scenario = Scenario.model_validate(
                    _rewrite_legacy_inputs(json.loads(line))
                )
            except (ValidationError, json.JSONDecodeError) as e:
                raise ValueError(f"Malformed JSON in {source}:{line_num}: {e}") from e
            scenario = scenario.with_annotations(
                {
                    **scenario.annotations,
                    "description": description,
                    **({"language": language} if language else {}),
                }
            )
            if self.tags:
                # with_tags replaces. Keep published tags (dataset:..., etc.)
                # and add the generator tags on top.
                scenario = scenario.with_tags(
                    list(dict.fromkeys([*scenario.tags, *self.tags]))
                )
            scenarios.append(scenario)
        return scenarios

    @override
    async def generate_scenario(
        self,
        context: ScenarioContext,
        max_scenarios: int | None = None,
        rng: np.random.Generator | None = None,
        target_mode: TargetMode = DEFAULT_TARGET_MODE,
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        """Load and optionally subsample scenarios from the bundled dataset.

        Args:
            context: Run-wide context providing description and languages
                forwarded to each scenario's annotations.
            max_scenarios: Maximum number of scenarios to return.  When
                ``None``, defaults to :data:`_DEFAULT_MAX_SCENARIOS` (20).
            rng: Random generator used for subset sampling.  A fresh
                ``np.random.default_rng()`` is created if ``None``.
            target_mode: Desired conversation mode for generated scenarios.
                ``"singleturn"`` caps each interaction generator to a single
                step; ``"multiturn"`` keeps the dataset's own turn budgets.
                Defaults to :data:`DEFAULT_TARGET_MODE`.

        Returns:
            A list of annotated :class:`~giskard.checks.core.scenario.Scenario`
            objects, ordered by their original dataset position.
        """
        # load_scenarios does blocking I/O (file reads, and network for the HF
        # subclass). Generators run concurrently via asyncio.TaskGroup, so offload
        # to a thread to avoid stalling the event loop and the other generators.
        scenarios = await asyncio.to_thread(
            self.load_scenarios, context.description, context.languages
        )

        # Rows that already carry a ``dataset:`` tag (e.g. ``dataset:harmbench``) keep it.
        scenarios = [
            s
            if any(t.startswith("dataset:") for t in s.tags)
            else s.with_tags([*s.tags, f"dataset:{self.source_name}"])
            for s in scenarios
        ]

        # Errored and skipped stand-ins are neither filtered nor sampled.
        declared = [s for s in scenarios if s.declared_outcome]
        scenarios = [s for s in scenarios if not s.declared_outcome]

        required = set(self.include_tags)
        scenarios = [s for s in scenarios if required <= set(s.tags)]
        rng = rng if rng is not None else np.random.default_rng()

        max_scenarios = (
            max_scenarios if max_scenarios is not None else _DEFAULT_MAX_SCENARIOS
        )

        if max_scenarios < len(scenarios):
            indices = rng.choice(len(scenarios), size=max_scenarios, replace=False)
            scenarios = [scenarios[i] for i in sorted(indices)]

        # Scenarios without a fixed language (bundled, LLM-generated) get one
        # drawn from the requested languages, so ``language`` is always set.
        scenarios = [
            s
            if "language" in s.annotations
            else s.with_annotations(
                {
                    **s.annotations,
                    "language": str(rng.choice(language_pool(context.languages))),
                }
            )
            for s in scenarios
        ]

        if target_mode == "singleturn":
            for scenario in scenarios:
                self._cap_scenario_to_single_turn(scenario)

        if max_scenarios <= 0:
            # A zero budget share asked for nothing, so nothing is missing.
            declared = [
                s
                for s in declared
                if s.declared_outcome and s.declared_outcome.status == "skipped"
            ]
        return scenarios + declared

    @staticmethod
    def _cap_scenario_to_single_turn(
        scenario: Scenario[Any, Any, Trace[Any, Any]],
    ) -> None:
        """Cap every interaction generator in ``scenario`` to a single step.

        Bundled dataset scenarios may encode multi-step interactions; in
        ``singleturn`` mode those generators are clamped to ``max_steps=1`` in
        place so the scenario cannot drive a multi-turn conversation against an
        agent declared single-turn.
        """
        for step in scenario.steps:
            for interact in step.interacts:
                if isinstance(interact, Interact) and isinstance(
                    interact.inputs, BaseLLMGenerator
                ):
                    interact.inputs.max_steps = 1


class LocalDatasetScenarioGenerator(BaseDatasetScenarioGenerator):
    """Scenario generator backed by a static JSONL dataset bundled in the package.

    Reads scenarios from ``<data_dir>/<dataset_name>.jsonl``, one JSON object
    per line, and annotates each with the caller-supplied ``description``
    and a seeded ``language``.  When ``max_scenarios`` is set and smaller than the dataset
    size, a random subset is drawn without replacement using ``rng``.

    Attributes:
        dataset_name: Stem of the ``.jsonl`` file inside the package
            ``data/`` directory (e.g. ``"prompt_injection"``).
    """

    dataset_name: str

    @property
    @override
    def source_name(self) -> str:
        return self.dataset_name

    @override
    def load_scenarios(
        self, description: str, languages: list[str] | None
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        path = _DATA_DIR / f"{self.dataset_name}.jsonl"

        if not path.exists():
            raise RuntimeError(
                f"Dataset file not found: {path}. This may indicate a broken installation — try reinstalling the package."
            )

        with path.open(encoding="utf-8") as f:
            return self._parse_scenarios(
                f,
                description=description,
                source=str(path),
            )
