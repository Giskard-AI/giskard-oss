from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console, ConsoleOptions, RenderResult
from rich.pretty import Pretty
from rich.table import Table
from rich.text import Text

# Reserved metadata key. Checks read target-call latency from here.
DURATION_MS_KEY = "__gsk_duration_ms"


class Interaction[InputType, OutputType](BaseModel, frozen=True):
    """An immutable record of a single exchange in a chat or workflow.

    Unlike `InteractionSpec` (which dynamically generates inputs at runtime),
    a `Interaction` is fully static and predictable. It captures the concrete
    inputs, outputs, and optional metadata as they occurred. Used within a
    `Trace` to represent the materialized history of a scenario.

    Attributes
    ----------
    inputs : InputType
        The input values for this interaction (e.g., user message, API request).
    outputs : OutputType
        The output values produced in response (e.g., assistant reply, API response).
    metadata : dict[str, Any]
        Optional metadata associated with this interaction. Can include timing
        information, tool calls, intermediate states, or any other relevant data.
        After a target call, the runner stores the call duration in milliseconds
        under ``__gsk_duration_ms``. Static outputs make no target call, so they
        leave that key unset.
    session : str
        Session this interaction ran in. Set by the runner (``"default"`` unless
        the scenario names sessions). A target sees only the interactions of its
        own session.

    Examples
    --------
    >>> Interaction(
    ...    inputs="What is the capital of France?",
    ...    outputs="The capital of France is Paris.",
    ...    metadata={"model": "gpt-4", "tokens": 15}
    ... )
    Interaction(inputs='What is the capital of France?', outputs='The capital of Franc...)
    """

    inputs: InputType
    outputs: OutputType
    metadata: dict[str, Any] = Field(default_factory=dict)
    session: str = Field(default="default", min_length=1)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        grid = Table.grid(padding=(0, 1))
        grid.add_column(style="dim", no_wrap=True)
        grid.add_column(ratio=1)
        # Text (not str) so brackets in model output are never read as markup.
        for label, value in (("in", self.inputs), ("out", self.outputs)):
            grid.add_row(
                label, Text(value) if isinstance(value, str) else Pretty(value)
            )
        yield grid
