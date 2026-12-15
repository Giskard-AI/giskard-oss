import inspect
from functools import cache
from typing import Any, Self, cast

from pydantic import (
    BaseModel,
    Field,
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

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        for idx, interaction in enumerate(self.interactions):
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
