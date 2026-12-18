import inspect
import json
from functools import cache
from typing import Any, Self, cast

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
)
from rich.console import Console, ConsoleOptions, RenderResult
from rich.rule import Rule

from ..exceptions import InteractionGenerationError
from ..protocols import InteractionGenerator
from ..types import Target
from .interaction import Interaction


class selectable(property):  # noqa: N801 - used like ``@property``
    """A property that selectors can read, but that dumps leave out by default.

    Use it for a derived value that ``*_key`` paths must reach (``trace.<name>``)
    but that must not appear in ``model_dump()``, exports or judge prompts.
    ``model_dump(context={"select": True})`` includes every one; a collection of
    names (``{"select": {"last"}}``) includes only those.
    """


_ANY = TypeAdapter(Any)

# The only place that knows the flag: pass as ``model_dump(context=SELECT_CONTEXT)``.
SELECT_CONTEXT: dict[str, Any] = {"select": True}


@cache
def _selectable_names(cls: type) -> tuple[str, ...]:
    # getattr_static: reading the attribute on the class must not trigger descriptors.
    return tuple(
        n
        for n in dir(cls)
        if isinstance(inspect.getattr_static(cls, n, None), selectable)
    )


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
        Selectable property (not in dumps) that returns the last interaction, or None if empty.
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

    @model_serializer(mode="wrap")
    def _dump(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        select = (info.context or {}).get("select")
        if not select:
            return data
        for name in _selectable_names(type(self)):
            if select is not True and name not in select:
                continue
            # shortcut: only top-level names are checked, nested include/exclude specs are ignored.
            if info.exclude and name in info.exclude:
                continue
            if info.include and name not in info.include:
                continue
            value = _ANY.dump_python(
                getattr(self, name),
                mode="json" if info.mode_is_json() else "python",
                by_alias=info.by_alias,
                exclude_none=info.exclude_none,
                exclude_unset=info.exclude_unset,
                exclude_defaults=info.exclude_defaults,
                round_trip=info.round_trip,
                serialize_as_any=info.serialize_as_any,
                context=info.context,
            )
            if value is not None or not info.exclude_none:
                data[name] = value
        return data

    @selectable
    def last(self) -> Interaction[InputType, OutputType] | None:
        """The last interaction in the trace, or None if the trace is empty.

        This selectable property is equivalent to `interactions[-1]` when interactions exist.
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

        The JSON dump of the whole trace: annotations and every interaction's
        ``session`` field stay visible, in chronological order. When a list in
        an interaction's ``inputs`` or ``outputs`` starts with the same list of
        the previous interaction of its session, such as a chat history that a
        stateless agent receives on every turn, the repeated items are replaced
        by one marker so the judge reads each of them once. A subclass defining
        its own ``_repr_prompt_`` replaces this, and gets the trace the check
        sees (a session view when sessions are used). Use ``self.full`` there to
        render every session.
        """
        data = self.full.model_dump(mode="json")
        previous: dict[str, dict[str, Any]] = {}
        for interaction, dumped in zip(self.full.interactions, data["interactions"]):
            before = previous.get(interaction.session, {})
            previous[interaction.session] = dict(dumped)
            for field in ("inputs", "outputs"):
                dumped[field] = _without_repeated_prefix(
                    dumped[field], before.get(field)
                )
        return json.dumps(data, indent=4)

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


def _without_repeated_prefix(value: Any, previous: Any) -> Any:
    if isinstance(value, dict) and isinstance(previous, dict):
        return {
            key: _without_repeated_prefix(item, previous.get(key))
            for key, item in value.items()
        }
    if (
        isinstance(value, list)
        and isinstance(previous, list)
        and previous
        and value[: len(previous)] == previous
    ):
        count = len(previous)
        marker = f"[{count} item{'s' if count > 1 else ''} repeated from the previous interaction]"
        return [marker, *value[count:]]
    return value
