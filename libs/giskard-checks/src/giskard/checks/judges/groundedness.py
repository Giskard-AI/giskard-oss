from typing import Any, ClassVar, override

from giskard.agents import TemplateReference
from pydantic import Field
from pydantic.experimental.missing_sentinel import MISSING

from ..core import Trace
from ..core.check import Check
from ..core.expressions import TraceExprStr
from ..core.extraction import JSONPathStr
from ..core.result import CheckResult
from ._inputs import ResolvableInput, error_if_unresolved, resolve_inputs
from .base import BaseLLMCheck, format_prompt_text, trace_with_current_turn


@Check.register("groundedness")
class Groundedness[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    BaseLLMCheck[InputType, OutputType, TraceType]
):
    """LLM-based check that validates answers are grounded in context.

    Uses an LLM to determine if an answer is properly supported by
    the provided context documents.

    Attributes
    ----------
    answer : str | MISSING
        The answer text to evaluate for groundedness. If omitted, extracted from
        the trace using ``target_key``.
    target_key : str
        JSONPath expression to extract the answer from the trace
        (default: "trace.last.outputs").

        Can use `trace.last` (preferred) or `trace.interactions[-1]` for JSONPath expressions.
    context : str | list[str] | MISSING
        Context documents that should support the answer. If omitted, extracted
        from the trace using ``context_key``.
    context_key : str
        JSONPath expression to extract the context from the trace
        (default: "trace.last.metadata.context").

        Can use `trace.last` (preferred) or `trace.interactions[-1]` for JSONPath expressions.
    context_expr : str | MISSING
        Trace expression selecting the context. Takes priority over ``context_key``;
        a directly provided ``context`` wins over both.
    judge : BaseJudge or None
        Judge backend (inherited from BaseLLMCheck). Legacy ``generator=`` is
        migrated to ``judge`` automatically.

    Examples
    --------
    >>> from giskard.agents import Generator
    >>> from giskard.checks import LLMChatJudge
    >>> check = Groundedness(
    ...     answer="The Eiffel Tower is in Paris.",
    ...     context=["Paris is the capital of France.", "It's located in Europe."],
    ...     judge=LLMChatJudge(generator=Generator(model="openai/gpt-4o")),
    ... )
    """

    answer: str | MISSING = Field(
        default=MISSING, description="Input source for the answer to evaluate"
    )
    default_target_expr: ClassVar[str] = "trace.last.outputs"
    target_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description=("Key to extract the answer from the trace."),
    )
    target_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the subject. Takes priority over target_key."
        ),
    )
    context: str | list[str] | MISSING = Field(
        default=MISSING, description="Input source for the reference context"
    )
    default_context_expr: ClassVar[str] = "trace.last.metadata.context"
    context_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description="Key to extract the context from the trace",
    )
    context_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the context. Takes priority over context_key."
        ),
    )

    def _resolvable_inputs(self) -> tuple[ResolvableInput, ResolvableInput]:
        return (
            # The answer is the subject under test, so its field is ``target_key``
            # even though the judge-facing label stays "answer".
            ResolvableInput(
                "answer",
                self.target_key,
                self.answer,
                "target_key",
                self.target_expr,
                self.default_target_expr,
            ),
            ResolvableInput(
                "context",
                self.context_key,
                self.context,
                expr=self.context_expr,
                default=self.default_context_expr,
            ),
        )

    def _template_inputs(
        self, trace: Trace[Any, Any], answer: Any, context: Any
    ) -> dict[str, Any]:
        return {
            "answer": answer,
            "context": context,
            "trace": trace,
        }

    @override
    def get_prompt(self) -> TemplateReference:
        return TemplateReference(template_name="giskard.checks::judges/groundedness.j2")

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Return ERROR when answer/context keys do not resolve; else run the judge."""
        inputs = self._resolvable_inputs()
        resolved = resolve_inputs(trace, *inputs)
        if early := error_if_unresolved(inputs, resolved):
            return early
        return await self._judge_inputs(trace, self._template_inputs(trace, *resolved))

    @override
    async def get_inputs(self, trace: Trace[InputType, OutputType]) -> dict[str, Any]:
        """Build template variables from resolved inputs.

        Returns
        -------
        dict[str, Any]
            Template variables with ``answer``, ``context``, and ``trace``
            (``trace`` is the shared SOM conversation input).
        """
        return self._template_inputs(
            trace, *resolve_inputs(trace, *self._resolvable_inputs())
        )

    @override
    def get_som_trace(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> Trace[Any, Any]:
        return trace_with_current_turn(
            trace,
            inputs=format_prompt_text(inputs["context"]),
            outputs=format_prompt_text(inputs["answer"]),
        )
