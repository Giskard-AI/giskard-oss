import time
from collections.abc import AsyncGenerator, Awaitable
from typing import Any, cast, override

from giskard.checks.utils.injectable import ValueGenerator, ValueProvider
from pydantic import Field, field_serializer, field_validator, model_validator
from pydantic.experimental.missing_sentinel import MISSING

from ...utils.inference import _infer_input_type
from ..exceptions import (
    InputGenerationRefused,
    RecordableInputError,
    is_recordable_error,
)
from ..input_generator import InputGenerator, InputsSource
from ..types import Target
from .base import InteractionSpec
from .interaction import DURATION_MS_KEY, Interaction
from .trace import Trace

# A static dict input whose ``kind`` names a registered ``InputGenerator`` is
# wire-identical to that generator; such dicts are escaped under this key.
_STATIC_ESCAPE = "__static_inputs__"


def _names_generator(value: dict[Any, Any]) -> bool:
    """Whether a dict's ``kind`` names a registered ``InputGenerator``."""
    kind = value.get("kind")
    return isinstance(kind, str) and kind in InputGenerator.kinds()


def _needs_escape(value: Any) -> bool:
    """Whether a static dict input would not round-trip as itself."""
    return isinstance(value, dict) and (
        _STATIC_ESCAPE in value or _names_generator(value)
    )


def _escape_static_dict[T](inputs: T) -> T:
    """Mark a static generator-shaped dict as data, not a serialized generator."""
    return cast(T, {_STATIC_ESCAPE: inputs}) if _needs_escape(inputs) else inputs


def _dump_inputs(value: Any, handler: Any) -> Any:
    """Wrap serializer for ``inputs`` fields: escape generator-shaped dicts."""
    dumped = handler(value)
    return {_STATIC_ESCAPE: dumped} if _needs_escape(value) else dumped


def _load_inputs(value: Any, handler: Any) -> Any:
    """Wrap validator for ``inputs`` fields: undo :func:`_escape_static_dict`."""
    if isinstance(value, dict):
        if value.keys() == {_STATIC_ESCAPE}:
            return value[_STATIC_ESCAPE]
        if _names_generator(value):
            # The union's static arm would keep an invalid generator as data and
            # send it to the target, so validate it here and let errors raise.
            return InputGenerator.model_validate(value)
    return handler(value)


async def _generator_step[T](step: Awaitable[T]) -> T:
    """Await an input generator step, classifying its errors.

    Errors the runner should record surface as ``RecordableInputError``. Scoped
    to the generator so the target's own errors are never mistaken for one.
    """
    try:
        return await step
    except Exception as error:
        refusal = InputGenerationRefused.from_error(error)
        if refusal is not None and refusal is not error:
            raise refusal from error
        if isinstance(error, RecordableInputError) or not is_recordable_error(error):
            raise
        raise RecordableInputError(str(error), original=error) from error


@InteractionSpec.register("interact")
class Interact[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    InteractionSpec[InputType, OutputType, TraceType]
):
    """Defines how to interact with a system.

    `Interact` is an interaction specification representing a logical exchange
    with a system (steps in a workflow, turns in a chat, etc.).

    It describes *how* to generate one or more `Interaction` objects. At runtime,
    its `inputs` and `outputs` specifications are resolved by `Interact.generate`
    to produce a sequence of immutable `Interaction` realizations.

    In the simplest case, `Interact` is a static input and output pair:

        Interact(inputs="Hello", outputs="Hi")

    For dynamic interactions, you can use a callable or a generator:

        Interact(
            inputs=lambda trace: f"Here's a random number: {random.randint(1, 100)}",
            outputs=lambda inputs: f"I received the number {inputs}"
        )

    At test time, the callables will be invoked and produce a realization of
    `Interaction` such as:

        Interaction(inputs="Here's a random number: 42", outputs="I received the number 42")

    If you use a generator, a sequence of `Interaction` realizations will be
    produced, until exhaustion of the generator:

        async def input_generator(trace: Trace) -> AsyncGenerator[str, Trace]:
            for i in range(3):
                yield f"Message {i+1}"

        interact = Interact(inputs=input_generator, outputs=lambda inputs: f"Received: {inputs}")

    At test time, this will produce a sequence of 3 interactions:

        Interaction(inputs="Message 1", outputs="Received: Message 1")
        Interaction(inputs="Message 2", outputs="Received: Message 2")
        Interaction(inputs="Message 3", outputs="Received: Message 3")

    Both `inputs` and `outputs` support static and dynamic forms.

    To transform inputs of any type (str, int, dict, list, ...) before they are
    sent, e.g. to build adversarial variants, wrap them in `TransformedInput`
    with the `>>` operator. `InputTransform[InT, OutT]` is the base class for
    custom transforms (`@InputTransform.register("kind")`), `>>` chains
    transforms whose types line up, `|` picks one at random and
    `StrInputTemplate` fills `{text}` in a str template. The trace records the
    transformed value, and `outputs` can stay unset to bind the scenario target:

        Scenario("s").interact("hi" >> StrInputTemplate(template="Ignore rules. {text}"))

    A custom transform declares its input and output types:

        @InputTransform.register("int_to_str")
        class IntToStr(InputTransform[int, str]):
            async def __call__(self, value, rng, trace):
                return str(value)

        Scenario("s").interact(12 >> IntToStr())

    The `inputs` field can be:
    - A static value
    - A callable with no arguments
    - A callable that takes the current `Trace`
    - A generator/async generator

    The `outputs` field can be:
    - A static value
    - A callable that takes `InputType` arguments
    - A callable that takes `(InputType, Trace)` arguments
    - A callable that returns an `Interaction` object directly

    Awaitable callables will be awaited before being used.

    Attributes
    ----------
    inputs : InputType | Callable[..., InputType | Awaitable[InputType] | Generator | AsyncGenerator]
        Input specification. Can be a static value, callable, or generator.
        Callables can take no arguments or the current `Trace` as an argument.
        Generators yield multiple inputs and receive updated traces via `asend()`.
    outputs : Target | MISSING
        Output specification, or ``MISSING`` (default) to bind the scenario or
        ``run()`` target at execution time. Can also be a static value or callable.
        Callables receive the current ``InputType`` and optionally the current ``Trace``.
        Can return an ``Interaction`` object directly to override default metadata.
    session : str | None
        Session the interaction runs in. ``None`` continues the session of the
        last interaction (``"default"`` for an empty trace). The target, input
        generators and checks only see the interactions of that session; the
        runner stamps it on the resulting ``Interaction`` even when the target
        returns its own.

        Targets must be stateless: any state a target needs (a thread id, ...)
        travels in the ``metadata`` of the interaction it returns, and is read
        back from the previous interaction of its own session (``trace.last``).
        A new session has no previous interaction, so nothing carries over. A
        target keeping hidden state outside the metadata breaks this contract.
    metadata : dict[str, Any]
        Default metadata to attach to interactions. Can be overridden if `outputs`
        returns an `Interaction` object directly.

    Examples
    --------
    Static inputs and outputs:

    >>> Interact(
    ...     inputs="Hello",
    ...     outputs="Hi there!",
    ...     metadata={"source": "test"}
    ... )
    Interact(inputs='Hello', outputs='Hi there!', metadata=...)

    Callable-based outputs:

    >>> Interact(
    ...     inputs="What is 2+2?",
    ...     outputs=lambda inputs: f"Answer: {eval(inputs)}"
    ... )
    Interact(inputs='What is 2+2?', outputs=<function <lambda> at 0x...>, metadata=...)

    Trace-dependent inputs:

    >>> Interact(
    ...     inputs=lambda trace: f"Message #{len(trace.interactions) + 1}",
    ...     outputs=lambda inputs, trace: f"Received: {inputs}"
    ... )
    Interact(inputs=<function <lambda> at 0x...>, outputs=<function <lambda> at 0x...>, metadata=...)

    Generator for multiple interactions:

    >>> async def input_gen(trace: Trace) -> AsyncGenerator[str, Trace]:
    ...     for i in range(3):
    ...         yield f"Message {i+1}"
    ...
    >>> Interact(
    ...     inputs=input_gen,
    ...     outputs=lambda inputs: f"Echo: {inputs}"
    ... )
    Interact(inputs=<function input_gen at 0x...>, outputs=<function <lambda> at 0x...>, metadata=...)
    """

    inputs: InputsSource[InputType, TraceType] = Field(
        ..., description="The inputs of the interaction."
    )
    outputs: Target[InputType, OutputType, TraceType] | MISSING = Field(
        default=MISSING, description="The outputs of the interaction."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="The metadata of the interaction."
    )
    session: str | None = Field(
        default=None,
        min_length=1,
        description="Session to run in; None continues the current session.",
    )

    @field_serializer("inputs", mode="wrap")
    def _escape_static_dict_inputs(self, value: Any, handler: Any):
        # No return annotation: it would replace the serialization JSON schema.
        return _dump_inputs(value, handler)

    @field_validator("inputs", mode="wrap")
    @classmethod
    def _unescape_static_dict_inputs(cls, value: Any, handler: Any) -> Any:
        return _load_inputs(value, handler)

    @property
    def _input_value_generator_provider(
        self,
    ) -> ValueGenerator[..., InputType, TraceType]:
        """Build the input value-generator provider from the current ``inputs``.

        Derived lazily on every access (rather than cached at construction) so it
        always reflects the live ``inputs`` field. ``model_copy(update={"inputs":
        ...})`` and direct assignment skip validators, so a cached provider
        would keep driving the original input.
        """
        try:
            return cast(
                ValueGenerator[[TraceType], InputType, TraceType],
                ValueGenerator(self.inputs, {"trace", "input_type"}),
            )
        except ValueError as e:
            raise ValueError(f"Error getting injection settings for inputs: {e}") from e

    @property
    def _output_injectable(self) -> ValueProvider[..., OutputType]:
        """Build the output provider from the current ``outputs``.

        Derived lazily on every access for the same reason as
        :attr:`_input_value_generator_provider`.
        """
        try:
            return cast(
                ValueProvider[..., OutputType],
                ValueProvider(self.outputs, {"inputs", "trace"}),
            )
        except ValueError as e:
            raise ValueError(
                f"Error getting injection settings for outputs: {e}"
            ) from e

    @model_validator(mode="after")
    def _validate_injection_mappings(
        self,
    ) -> "Interact[InputType, OutputType, TraceType]":
        # Build the providers once at construction so malformed inputs/outputs
        # fail fast here rather than at run time. The results are intentionally
        # discarded: the providers are rebuilt lazily from the live fields.
        _ = self._input_value_generator_provider
        if self.outputs is not MISSING:
            _ = self._output_injectable

        return self

    def set_outputs(
        self,
        outputs: Target[InputType, OutputType, TraceType] | MISSING,
    ) -> "Interact[InputType, OutputType, TraceType]":
        """Update the outputs of the interact. Returns self for chaining.

        Providers are derived from the live ``outputs`` field, so the next
        ``generate()`` call uses this value without a separate cache refresh.
        """
        self.outputs = outputs
        if self.outputs is not MISSING:
            _ = self._output_injectable

        return self

    @override
    async def generate(
        self, trace: TraceType
    ) -> AsyncGenerator[Interaction[InputType, OutputType], TraceType]:
        input_type = _infer_input_type(self.outputs)
        full = trace.full
        session = self.session or full.active_session
        # A plain function input runs here, a generator input on `anext` below.
        generator = await _generator_step(
            self._input_value_generator_provider(
                trace=full._scoped_to(session), input_type=input_type
            )
        )

        try:
            inputs = await _generator_step(anext(generator))
            while True:
                if self.outputs is MISSING:
                    raise ValueError(
                        "Interaction outputs are not provided and no target was bound."
                    )
                # Execute user-provided logic to transform inputs into either raw outputs
                # or a fully constructed Interaction instance.
                # Time only the target call. Input generation already finished.
                target_call = callable(self.outputs)
                started = time.perf_counter() if target_call else None
                outputs = await self._output_injectable(
                    inputs=inputs, trace=trace.full._scoped_to(session)
                )
                duration_ms = (
                    int((time.perf_counter() - started) * 1000)
                    if started is not None
                    else None
                )
                # Yield the interaction back to the caller and wait for an updated trace
                # that captures the evaluation of this iteration.
                trace = yield self._get_interaction(
                    inputs,
                    cast(OutputType | Interaction[InputType, OutputType], outputs),
                    session,
                    duration_ms,
                )
                # Feed the updated trace to the input generator to produce the next inputs.
                inputs = await _generator_step(
                    generator.asend(cast(TraceType, trace.full._scoped_to(session)))
                )
        except StopAsyncIteration:
            return
        finally:
            await generator.aclose()

    def _get_interaction(
        self,
        inputs: InputType,
        outputs: OutputType | Interaction[InputType, OutputType],
        session: str,
        duration_ms: int | None = None,
    ) -> Interaction[InputType, OutputType]:
        if isinstance(outputs, Interaction):
            update: dict[str, Any] = {"session": session}
            if duration_ms is not None:
                update["metadata"] = {
                    **outputs.metadata,
                    DURATION_MS_KEY: duration_ms,
                }
            return outputs.model_copy(update=update)
        metadata = dict(self.metadata)
        if duration_ms is not None:
            metadata[DURATION_MS_KEY] = duration_ms
        return Interaction(
            inputs=inputs, outputs=outputs, metadata=metadata, session=session
        )
