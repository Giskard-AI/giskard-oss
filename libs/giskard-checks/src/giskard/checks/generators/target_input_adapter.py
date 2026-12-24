from collections.abc import AsyncGenerator
from typing import Any, override

from pydantic import BaseModel, Field, field_serializer, field_validator

from ..core import Trace
from ..core.input_generator import InputGenerator, InputsSource, transform_inputs
from ..core.interaction.interact import _dump_inputs, _load_inputs
from ..core.mixin import WithGeneratorMixin
from .dataset import resolve_template, substitute_prompt


@InputGenerator.register("target_input_adapter")
class TargetInputAdapter[TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    InputGenerator[TraceType], WithGeneratorMixin
):
    """Bind a text source to the target's input type at run time.

    ``inputs`` takes whatever ``Interact.inputs`` takes and yields ``str``. Each
    text is passed on unchanged for a ``str`` (or unknown) target, and placed in
    a valid instance through an LLM-written, schema-only template for a
    ``BaseModel`` target. The LLM never sees the text.

    Attributes
    ----------
    inputs : InputsSource[str, Trace]
        The text source (static value, callable, generator, ``source >> transform``).
    generator : BaseGenerator, optional
        LLM used to write the template; defaults to the global default generator.
    """

    inputs: InputsSource[str, TraceType] = Field(
        ..., description="The text source to adapt to the target's input type."
    )

    @field_serializer("inputs", mode="wrap")
    def _escape_static_dict_inputs(self, value: Any, handler: Any) -> Any:
        return _dump_inputs(value, handler)

    @field_validator("inputs", mode="wrap")
    @classmethod
    def _unescape_static_dict_inputs(cls, value: Any, handler: Any) -> Any:
        return _load_inputs(value, handler)

    async def _bind(self, text: str, input_type: type[Any] | None) -> Any:
        if not text:
            raise ValueError("Cannot bind empty text to the target input")
        if input_type is None or input_type is str:
            return text
        if not (isinstance(input_type, type) and issubclass(input_type, BaseModel)):
            raise TypeError(
                f"Target input type must be str or a pydantic BaseModel, got {input_type!r}"
            )
        template = await resolve_template(self._generator, input_type)
        assert template.message is not None  # resolve_template raises otherwise
        return substitute_prompt(template.message, text)

    @override
    def __call__(
        self, trace: TraceType, input_type: type[Any] | None = None
    ) -> AsyncGenerator[Any, TraceType]:
        """Yield each inner text bound to ``input_type``.

        Parameters
        ----------
        trace : Trace
            The current trace; each value sent back is forwarded to the source.
        input_type : type or None, optional
            The target's input type: ``None``/``str``, or a ``BaseModel`` subclass.

        Returns
        -------
        AsyncGenerator
            Bound values; receives the trace after each interaction.

        Raises
        ------
        ValueError
            If a text value is empty.
        TypeError
            If ``input_type`` is neither ``str`` nor a ``BaseModel`` subclass.
        """

        async def bind(text: str, _: TraceType) -> Any:
            return await self._bind(text, input_type)

        return transform_inputs(self.inputs, bind, trace)
