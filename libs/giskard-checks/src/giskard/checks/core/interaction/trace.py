import json
from typing import Any, Self, cast

from pydantic import BaseModel, Field, PrivateAttr, computed_field
from rich.console import Console, ConsoleOptions, RenderResult
from rich.rule import Rule

from ..exceptions import InteractionGenerationError
from ..protocols import InteractionGenerator
from ..types import Target
from .interaction import Interaction


class Trace[InputType, OutputType](BaseModel, frozen=True):
    """Immutable history of interactions in a scenario.

    A trace accumulates all interactions that have occurred during scenario
    execution. It is passed to checks for validation and to interaction specs
    for generating subsequent interactions.

    The trace is immutable (frozen=True), ensuring that checks and specs cannot
    accidentally modify the history. New interactions are added by creating
    new trace instances.

    Attributes
    ----------
    interactions : list[Interaction[InputType, OutputType]]
        Ordered list of all interactions that have occurred. The most recent
        interaction is at `interactions[-1]`.
    last : Interaction[InputType, OutputType] | None
        Computed field that returns the last interaction in the trace, or None if empty.
        Equivalent to `interactions[-1]` if interactions exist, None otherwise.
        Available in Python code, Jinja2 prompt templates, and JSONPath expressions.

    Examples
    --------
    >>> trace = Trace[str, str](interactions=[
    ...    Interaction(inputs="Hello", outputs="Hi there!"),
    ...    Interaction(inputs="How are you?", outputs="I'm doing well, thanks!"),
    ... ])

    Access the most recent interaction in a trace:
    >>> last_interaction = trace.last
    >>> last_interaction
    Interaction[str, str](inputs='How are you?', ...)

    Use in JSONPath expressions:
    >>> from giskard.checks import Groundedness
    >>> check = Groundedness(target_key="trace.last.outputs")

    Access all outputs:
    >>> all_outputs = [interaction.outputs for interaction in trace.interactions]
    >>> all_outputs
    ['Hi there!', "I'm doing well, thanks!"]
    """

    interactions: list[Interaction[InputType, OutputType]] = Field(default_factory=list)

    annotations: dict[str, Any] = Field(
        default_factory=dict,
        description="Shared Scenario/Trace-level annotations.",
    )

    # Set only on session views: the full trace the view was filtered from, and
    # the session it shows. A view never forks (see `with_interaction`).
    _full: "Trace[Any, Any] | None" = PrivateAttr(default=None)
    _session_name: str | None = PrivateAttr(default=None)

    @property
    def full(self) -> "Trace[InputType, OutputType]":
        """The whole flat trace (all sessions); ``self`` unless this is a session view."""
        return self if self._full is None else self._full

    @property
    def active_session(self) -> str:
        """Session of the last interaction run, or ``"default"`` for an empty trace."""
        full = self.full
        return full.interactions[-1].session if full.interactions else "default"

    @property
    def sessions(self) -> dict[str, Self]:
        """Session views by name, in first-appearance order.

        A plain property (not a computed field): it stays out of ``model_dump``,
        judge prompts and exports.
        """
        names = dict.fromkeys(i.session for i in self.full.interactions)
        return {name: self.session(name) for name in names}

    def path_document(self, *, with_sessions: bool = False) -> dict[str, Any]:
        """The data JSONPath expressions run against.

        ``sessions`` is a property, so it is added only on request: always
        including it would make descendant queries (``trace..x``) match every
        session twice.
        """
        data = self.model_dump()
        if with_sessions:
            data["sessions"] = {n: v.model_dump() for n, v in self.sessions.items()}
        return data

    def session(self, name: str) -> Self:
        """Return the view of one session: a copy of this trace type restricted to it.

        An unknown name yields an empty view.
        """
        full = self.full
        view = full.model_copy(
            update={"interactions": [i for i in full.interactions if i.session == name]}
        )
        view._full = full  # pyright: ignore[reportAttributeAccessIssue]
        view._session_name = name  # pyright: ignore[reportAttributeAccessIssue]
        return cast(Self, view)

    def _scoped_to(self, name: str) -> Self:
        """The trace handed to targets, generators and checks while ``name`` runs.

        A trace with no other session is returned as is, so scenarios that never
        name a session see exactly what they always did.
        """
        full = self.full
        if all(i.session == name for i in full.interactions):
            return cast(Self, full)
        return self.session(name)

    @computed_field
    @property
    def last(self) -> Interaction[InputType, OutputType] | None:
        """The last interaction in the trace, or None if the trace is empty.

        This computed field is equivalent to `interactions[-1]` when interactions exist.
        It's convenient for use in Python code, Jinja2 prompt templates, and JSONPath
        expressions (e.g., `trace.last.outputs`).

        Examples
        --------
        ```python
        # In Python code
        last_interaction = trace.last

        # In JSONPath expressions
        check = Groundedness(target_key="trace.last.outputs")

        # In Jinja2 templates
        # {{ trace.last.outputs }}
        ```
        """
        return self.interactions[-1] if self.interactions else None

    @classmethod
    async def from_interactions(
        cls,
        *interactions: Interaction[InputType, OutputType]
        | InteractionGenerator[Interaction[InputType, OutputType], Self],
    ) -> Self:
        return await cls().with_interactions(*interactions)

    async def with_interactions(
        self,
        *interactions: Interaction[InputType, OutputType]
        | InteractionGenerator[Interaction[InputType, OutputType], Self],
    ) -> Self:
        """Return a trace extended with every given interaction, in order.

        Parameters
        ----------
        *interactions : Interaction or InteractionGenerator
            Concrete interactions to append and specifications to generate from.

        Returns
        -------
        Self
            Trace containing every successfully generated interaction.

        Raises
        ------
        InteractionGenerationError
            If generation fails, with the progress made by this call and every
            preceding one in `partial_trace`, and the original error chained as
            its cause.
        """
        trace = self

        for interaction in interactions:
            trace = await trace.with_interaction(interaction)

        return trace

    async def with_interaction(
        self,
        interaction: (
            Interaction[InputType, OutputType]
            | InteractionGenerator[Interaction[InputType, OutputType], Self]
        ),
    ) -> Self:
        """Return a trace extended with one interaction or generated sequence.

        Parameters
        ----------
        interaction : Interaction or InteractionGenerator
            Concrete interaction to append or specification that generates interactions.

        Returns
        -------
        Self
            Trace containing every successfully generated interaction.

        Raises
        ------
        InteractionGenerationError
            If generation fails, with the completed progress in `partial_trace` and
            the original error chained as its cause.
        """
        if self._full is not None:
            return cast(Self, await self._full.with_interaction(interaction))  # pyright: ignore[reportArgumentType]

        if isinstance(interaction, Interaction):
            return self.model_copy(
                update={"interactions": self.interactions + [interaction]}
            )

        trace = self
        generator = None
        try:
            generator = interaction.generate(self)
            trace = await self.with_interaction(await anext(generator))
            while True:
                trace = await trace.with_interaction(await generator.asend(trace))
        except StopAsyncIteration:
            return trace
        except InteractionGenerationError:
            # A nested spec already wrapped this failure. Its partial trace was
            # built from ours, so it holds strictly more progress; re-wrapping
            # would bury the root cause one level deeper and drop that progress.
            raise
        except Exception as error:
            raise InteractionGenerationError(trace) from error
        finally:
            if generator is not None:
                await generator.aclose()

    # TODO def steps() -> list[list[Interaction[InputType, OutputType]]]: # Index based

    def _repr_prompt_(self) -> str:
        """Render the full trace for judges.

        With zero or one session this is the plain JSON dump; with several,
        interactions are grouped under one header per session. A subclass
        defining its own ``_repr_prompt_`` replaces this and gets the full trace.
        """
        full = self.full
        sessions = full.sessions
        if len(sessions) <= 1:
            return json.dumps(full.model_dump(mode="json"), indent=4)

        return "\n\n".join(
            f"## Session: {name}\n"
            + json.dumps(
                [i.model_dump(mode="json") for i in view.interactions], indent=4
            )
            for name, view in sessions.items()
        )

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        # Global numbers match `last_interaction_index`, also inside a view.
        numbered = [
            (idx, interaction)
            for idx, interaction in enumerate(self.full.interactions)
            if self._session_name in (None, interaction.session)
        ]
        grouped = self._session_name is None and len(self.sessions) > 1
        current = None
        for idx, interaction in numbered:
            if grouped and interaction.session != current:
                current = interaction.session
                yield Rule(f"Session {current}", style="bold cyan")
            yield Rule(f"Interaction {idx + 1}", style="bold")
            yield from interaction.__rich_console__(console, options)

    @classmethod
    def for_target[In, Out, Tr: Trace](  # pyright: ignore[reportMissingTypeArgument]
        cls, target: Target[In, Out, Tr]
    ) -> Tr:
        # Local import: utils.inference imports Trace, so a module-level import
        # here would create a circular import at load time.
        from ...utils.inference import _infer_trace_type

        target_type = _infer_trace_type(target)
        if target_type is None:
            return cast(Tr, cls())

        return target_type()
