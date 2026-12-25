from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator
from pydantic.experimental.missing_sentinel import MISSING

from ._run_sync import run_sync as _run_sync
from .check import Check
from .input_generator import InputGenerator
from .interaction import Interact, InteractionSpec, Trace
from .result import ScenarioResult
from .types import GeneratorType, Target


class Step[InputType, OutputType, TraceType: Trace](BaseModel):  # pyright: ignore[reportMissingTypeArgument]
    """A scenario step: a sequence of interactions followed by checks.

    Each step corresponds to one TestCase at runtime: interactions are applied
    to the trace, then checks validate the resulting trace state.

    Notes
    -----
    Unknown fields are rejected (``extra="forbid"``). Both fields default to an
    empty list, so a misspelled key would otherwise be dropped silently and
    yield a step that runs its interactions but asserts nothing -- a suite that
    tests nothing looks identical to one that passes.
    """

    # Rationale and the subclass rule: see ``Discriminated`` in giskard-core.
    # (``Step`` is a plain ``BaseModel``, but the same config-merge rule holds.)
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    interacts: list[InteractionSpec[InputType, OutputType, TraceType]] = Field(
        default_factory=list,
        description="Interaction specs to execute in this step.",
    )
    checks: list[Check[InputType, OutputType, TraceType]] = Field(
        default_factory=list,
        description="Checks to run after the interactions.",
    )


class DeclaredOutcome(BaseModel, frozen=True):
    """An outcome known before the run: the scenario is reported, not executed."""

    status: Literal["errored", "skipped"]
    reason: str = Field(min_length=1)


class Scenario[InputType, OutputType, TraceType: Trace](BaseModel):  # pyright: ignore[reportMissingTypeArgument]
    """A scenario composed of steps, each containing interacts and checks.

    A scenario executes steps sequentially, maintaining a shared trace that
    accumulates all interactions. Execution stops immediately if any check fails.

    Each step groups:
    - **Interacts** (InteractionSpec): Add interactions to the trace
    - **Checks**: Validate the current trace state

    Use the fluent API to build a scenario, then call ``run()``:

        from giskard.checks import Scenario, Equals
        scenario = (
            Scenario("multi_step_test")
            .interact("Hello", lambda inputs: "Hi")
            .check(Equals(expected_value="Hi", target_key="trace.last.outputs"))
        )
        result = await scenario.run()

    For advanced usage you can instantiate with pre-filled steps or use
    ``extend()`` for a flat list of components:

        from giskard.checks import Scenario, Interact, Equals
        scenario = Scenario(
            name="multi_step_test",
            steps=[
                Step(
                    interacts=[Interact(inputs="Hello", outputs="Hi")],
                    checks=[Equals(expected_value="Hi", target_key="trace.last.outputs")],
                ),
            ],
        )
        result = await scenario.run()

    Attributes
    ----------
    name : str
        Scenario identifier.
    steps : list[Step]
        Steps to execute. Each step groups interacts and checks.
    trace_type : type[TraceType] | None
        Optional custom trace type to use. If not provided, the trace type will be
        inferred from the components. Useful when using custom trace subclasses
        with additional `@selectable` properties or methods.
    annotations : dict[str, Any]
        Key-value pairs merged into the trace at run start.
        Can be accessed as `trace.annotations` during scenario execution.
    target : Target[InputType, OutputType, TraceType] | MISSING
        Default SUT for interactions whose outputs are ``MISSING`` when no
        per-call ``target`` is passed to ``run`` (see ``with_target``).
    multiple_runs : int
        Default upper bound on how many times to execute the full scenario (each
        execution uses a fresh trace). Each run must pass for the next to run;
        execution stops on the first non-passing run (FAIL, ERROR, or SKIP). This
        is not a "retry until one success" mode.
    tags : list[str]
        Flat ``'Key:Value'`` labels for grouping and Hub upload alignment.
        Tags without ``:`` are bare boolean labels.

    Notes
    -----
    Unlike ``Check``, ``Scenario`` deliberately does **not** set
    ``extra="forbid"``. Scenarios are parsed from JSONL hosted in remote
    Hugging Face dataset repositories (see ``HuggingFaceDatasetScenarioGenerator``
    in ``giskard-scan``). User datasets release independently of this package,
    while the pinned default datasets reach users through a package release.
    Forbidding extras would make any field added upstream an instant hard failure
    for every already-installed version, so tolerating unknown keys is the correct policy
    at this boundary. Strictness stays where the input is user-authored, such as
    ``Check``. Note that unknown keys are silently dropped: scenario metadata
    that must survive parsing belongs in ``annotations``, not at the top level.
    """

    name: str = Field(
        default="Unnamed Scenario",
        description="Scenario name",
    )
    steps: list[Step[InputType, OutputType, TraceType]] = Field(
        default_factory=list,
        description="Steps to execute. Each step groups interacts and checks.",
    )
    trace_type: type[TraceType] | None = Field(
        default=None,
        description="Type of trace to use for the scenario. If not provided, the trace type will be inferred from the components.",
    )
    annotations: dict[str, Any] = Field(
        default_factory=dict,
        description="Scenario-level annotations that will be injected in the trace.",
    )
    target: Target[InputType, OutputType, TraceType] | MISSING = Field(
        default=MISSING,
        description="Scenario-level target SUT that will be used to replace MISSING outputs.",
    )
    multiple_runs: int = Field(
        default=1,
        description=(
            "Default maximum number of full scenario executions (fresh trace per run). "
            "Each run must pass overall for another to run; stops on first non-passing run. "
            "Not a retry-until-success loop."
        ),
        ge=1,
        strict=True,
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Flat 'Key:Value' labels for grouping and Hub upload alignment.",
    )

    declared_outcome: DeclaredOutcome | None = Field(
        default=None,
        description="Set by errored() or skipped(): the runner reports it without running steps.",
    )

    _session: str | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _steps_or_declared_outcome(self) -> Self:
        if self.steps and self.declared_outcome is not None:
            raise ValueError("A scenario with a declared outcome cannot have steps")
        return self

    def __init__(
        self,
        name: str | None = None,
        /,
        **kwargs: Any,
    ) -> None:
        """Initialize a scenario. Name can be passed positionally: Scenario(\"my_name\")."""
        if name is not None:
            kwargs["name"] = name
        super().__init__(**kwargs)

    def _with_session(
        self, interaction: InteractionSpec[InputType, OutputType, TraceType]
    ) -> InteractionSpec[InputType, OutputType, TraceType]:
        # Imported here because the spy module imports from core.
        from ..testing.spy import WithSpy

        if self._session is None:
            return interaction
        if isinstance(interaction, WithSpy):
            inner = self._with_session(interaction.interaction_generator)
            if inner is interaction.interaction_generator:
                return interaction
            return interaction.model_copy(update={"interaction_generator": inner})
        if isinstance(interaction, Interact) and interaction.session is None:
            return interaction.model_copy(update={"session": self._session})
        return interaction

    def _append_step(self) -> Step[InputType, OutputType, TraceType]:
        """Append a new step."""
        if self.declared_outcome is not None:
            raise ValueError("Cannot add steps: the scenario has a declared outcome")
        step = Step(interacts=[], checks=[])
        self.steps.append(step)
        return step

    def _last_step(self) -> Step[InputType, OutputType, TraceType]:
        """Return the last step. Create one if none exists."""
        if not self.steps:
            return self._append_step()

        return self.steps[-1]

    def _ensure_step_for_interactions(self) -> Step[InputType, OutputType, TraceType]:
        """Return the last step for appending interactions. Create a new step if the last step has checks or if no step exists."""
        step = self._last_step()
        if step.checks:
            return self._append_step()
        return step

    def interact(
        self,
        inputs: (
            InputGenerator[TraceType]
            | GeneratorType[[], InputType, None]
            | GeneratorType[[TraceType], InputType, TraceType]
        ),
        outputs: Target[InputType, OutputType, TraceType] | MISSING = MISSING,
        metadata: dict[str, object] | None = None,
        session: str | None = None,
    ) -> Self:
        """Add an interaction to the scenario.

        Creates an `Interact` with the provided inputs and outputs and adds
        it to the current step. Supports static values, callables, and generators
        just like `Interact`. If the current step already has checks, a new step
        is created first.

        Parameters
        ----------
        inputs : InputType | InputGenerator | Generator | Callable
            Input specification: static value, ``InputGenerator``, generator, or
            callable producing inputs (same options as ``Interact``).
        outputs : Target | MISSING, optional
            Output specification, or ``MISSING`` to use the scenario-level
            or ``run()``-level target. Defaults to ``MISSING``.
        metadata : dict[str, object] | None
            Optional metadata to attach to the interaction.
        session : str | None
            Session to run in; defaults to the one set with :meth:`session`.

        Returns
        -------
        Self
            This scenario for method chaining.
        """
        interaction = Interact(
            inputs=inputs,
            outputs=outputs,
            metadata=metadata or {},
            session=session,
        )
        return self.add_interaction(interaction)

    def session(self, name: str) -> Self:
        """Run every later interact without its own session in session ``name``.

        Adds no step. Stays in effect until changed.
        """
        if not name:
            raise ValueError("Session name must not be empty")
        self._session = name
        return self

    def check(self, check: Check[InputType, OutputType, TraceType]) -> Self:
        """Add a check to the scenario."""
        step = self._last_step()
        step.checks.append(check)
        return self

    def checks(self, *checks: Check[InputType, OutputType, TraceType]) -> Self:
        """Add multiple checks to the scenario."""
        step = self._last_step()
        step.checks.extend(checks)
        return self

    def add_interaction(
        self,
        interaction: InteractionSpec[InputType, OutputType, TraceType],
    ) -> Self:
        """Add a custom InteractionSpec to the scenario."""
        step = self._ensure_step_for_interactions()
        step.interacts.append(self._with_session(interaction))
        return self

    def add_interactions(
        self, *interactions: InteractionSpec[InputType, OutputType, TraceType]
    ) -> Self:
        """Add multiple InteractionSpec objects to the scenario."""
        step = self._ensure_step_for_interactions()
        step.interacts.extend(self._with_session(i) for i in interactions)
        return self

    def append(
        self,
        component: (
            InteractionSpec[InputType, OutputType, TraceType]
            | Check[InputType, OutputType, TraceType]
        ),
    ) -> Self:
        """Append any component to the scenario."""
        if isinstance(component, Check):
            return self.check(component)
        return self.add_interaction(component)

    def extend(
        self,
        *components: (
            InteractionSpec[InputType, OutputType, TraceType]
            | Check[InputType, OutputType, TraceType]
        ),
    ) -> Self:
        """Extend the scenario with multiple components of any type."""
        for component in components:
            self.append(component)
        return self

    def with_annotations(self, annotations: dict[str, Any]) -> Self:
        """Set scenario-level annotations.

        Annotations provide shared, read-only context available on the Trace
        as `trace.annotations` during scenario execution.

        Parameters
        ----------
        annotations : dict[str, Any]
            Key-value pairs merged into the trace at run start.
            Can be accessed as `trace.annotations` during scenario execution.

        Returns
        -------
        Self
            This scenario for method chaining.
        """
        self.annotations = annotations
        return self

    def with_target(
        self,
        target: Target[InputType, OutputType, TraceType],
    ) -> Self:
        """Set the default SUT for interactions with ``MISSING`` outputs.

        Parameters
        ----------
        target : Target[InputType, OutputType, TraceType]
            Callable that produces outputs given inputs (and optionally the trace).

        Returns
        -------
        Self
            This scenario for method chaining.
        """
        self.target = target
        return self

    def with_tags(self, tags: list[str]) -> Self:
        """Set scenario tags for grouping and Hub upload.

        Parameters
        ----------
        tags : list[str]
            Flat strings in 'Key:Value' format. Tags without ':' are bare labels.

        Returns
        -------
        Self
            This scenario for method chaining.
        """
        self.tags = tags
        return self

    def errored(self, reason: str) -> Self:
        """Declare that this scenario could not be produced.

        Running it reports ERROR with ``reason``; no step or target is run.
        """
        return self._declare(DeclaredOutcome(status="errored", reason=reason))

    def skipped(self, reason: str) -> Self:
        """Declare that this scenario does not apply.

        Running it reports SKIP with ``reason``; no step or target is run.
        """
        return self._declare(DeclaredOutcome(status="skipped", reason=reason))

    def _declare(self, outcome: DeclaredOutcome) -> Self:
        if self.steps or self.declared_outcome is not None:
            raise ValueError("An outcome can only be declared on an empty scenario")
        self.declared_outcome = outcome
        return self

    def run_sync(
        self,
        target: Target[InputType, OutputType, TraceType] | MISSING = MISSING,
        return_exception: bool = False,
        multiple_runs: int | None = None,
    ) -> ScenarioResult[TraceType]:
        """Blocking version of :meth:`run`, with the same arguments and result.

        Each call creates a new event loop. Targets and checks that retain
        loop-bound state, such as asyncio semaphores, cannot reuse that state
        across calls. Use one async context and :meth:`run` for such objects.

        Raises
        ------
        RuntimeError
            If called while an asyncio event loop is already running. In that
            case, use ``await scenario.run(...)`` instead.
        """
        return _run_sync(self.run, target, return_exception, multiple_runs)

    async def run(
        self,
        target: Target[InputType, OutputType, TraceType] | MISSING = MISSING,
        return_exception: bool = False,
        multiple_runs: int | None = None,
    ) -> ScenarioResult[TraceType]:
        """Execute the scenario via the default runner, with optional multiple runs.

        Each run executes all steps in order with a trace shared across those
        steps: interaction specs update the trace, then checks validate it and
        stop that run on failure. When more than one run is configured, the
        scenario is executed up to that many times, with a fresh trace each time.
        Each run must pass overall for the next to run. Execution stops early on
        the first non-passing run (FAIL, ERROR, or SKIP). Multi-run is not
        equivalent to retrying until a single passing outcome.

        Parameters
        ----------
        target : Target | MISSING, optional
            SUT used to replace ``MISSING`` outputs on ``Interact`` specs.
            Defaults to ``MISSING``; overrides the scenario's ``target`` when set.
        return_exception : bool, default False
            If True, exceptions raised by checks become ``CheckResult.error``
            entries instead of propagating.
        multiple_runs : int | None, optional
            Optional cap on full scenario executions. When provided, it overrides
            the scenario-level ``multiple_runs`` value.

        Returns
        -------
        ScenarioResult[TraceType]
            Aggregated step results, timing, and final trace from the last run executed, including multi-run metadata.
        """
        # Lazy import to avoid circular dependency
        from ..scenarios.runner import get_runner

        runner = get_runner()
        return await runner.run(
            self,
            target=target,
            return_exception=return_exception,
            multiple_runs=multiple_runs,
        )
