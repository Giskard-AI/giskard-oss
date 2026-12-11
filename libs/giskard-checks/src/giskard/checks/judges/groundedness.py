from typing import Any, override

from giskard.agents import TemplateReference
from pydantic import Field
from pydantic.experimental.missing_sentinel import MISSING

from ..core import Trace
from ..core.check import Check
from ..core.expressions import TraceExprStr
from ..core.extraction import JSONPathStr, provided_or_resolve
from ..core.result import CheckResult
from ._inputs import error_if_unresolved_answer_or_context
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
    target_key: JSONPathStr = Field(
        default="trace.last.outputs",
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
    context_key: JSONPathStr = Field(
        default="trace.last.metadata.context",
        description="Key to extract the context from the trace",
    )

    @override
    def get_prompt(self) -> TemplateReference:
        return TemplateReference(template_name="giskard.checks::judges/groundedness.j2")

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Return ERROR when answer/context keys do not resolve; else run the judge."""
        if early := error_if_unresolved_answer_or_context(
            trace,
            answer=self.answer,
            answer_key=self.target_key,
            answer_expr=self.target_expr,
            context=self.context,
            context_key=self.context_key,
        ):
            return early
        return await super().run(trace)

    @override
    async def get_inputs(self, trace: Trace[InputType, OutputType]) -> dict[str, Any]:
        """Build template variables from resolved inputs.

        Parameters
        ----------
        trace : Trace
            Trace for resolving inputs.

        Returns
        -------
        dict[str, Any]
            Template variables with ``answer``, ``context``, and ``trace``
            (``trace`` is the shared SOM conversation input).
        """
        answer = format_prompt_text(
            provided_or_resolve(
                trace,
                key=self.target_key,
                value=self.answer,
                expr=self.target_expr,
            )
        )
        context = format_prompt_text(
            provided_or_resolve(trace, key=self.context_key, value=self.context)
        )
        return {
            "answer": answer,
            "context": context,
            "trace": trace,
        }

    @override
    def get_som_trace(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> Trace[Any, Any]:
        return trace_with_current_turn(
            trace, inputs=inputs["context"], outputs=inputs["answer"]
        )
