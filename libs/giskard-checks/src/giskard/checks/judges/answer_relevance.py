from typing import Any, ClassVar, override

from giskard.agents import TemplateReference
from pydantic import Field
from pydantic.experimental.missing_sentinel import MISSING

from ..core import Interaction, Trace
from ..core.check import Check
from ..core.expressions import TraceExprStr
from ..core.extraction import JSONPathStr
from ..core.result import CheckResult
from ._inputs import ResolvableInput, error_if_unresolved, resolve_inputs
from .base import BaseLLMCheck, trace_with_current_turn


@Check.register("answer_relevance")
class AnswerRelevance[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    BaseLLMCheck[InputType, OutputType, TraceType]
):
    """LLM-based check that evaluates whether the model's answer is relevant to the question.

    Uses an LLM to judge if the final answer directly and appropriately addresses the
    final question, taking into account the full conversation history. This prevents
    the judge from mis-scoring locally-reasonable answers that are off-topic given
    prior turns (e.g., a zoology answer to a programming question).

    Only the **current** turn (``question`` / ``answer``) is scored. Prior turns are
    passed as read-only history so the judge can understand user intent—not to
    penalise earlier irrelevant exchanges.

    Attributes
    ----------
    question : str | MISSING
        The question to evaluate relevance against. When provided, takes priority
        over ``question_key``. If omitted, extracted from the trace using ``question_key``.
    question_key : JSONPathStr
        JSONPath expression to extract the question from the trace
        (default: ``"trace.last.inputs"``).
    question_expr : str | MISSING
        Trace expression selecting the question. Takes priority over
        ``question_key``; a directly provided ``question`` wins over both.
    answer : str | MISSING
        The answer to evaluate. When provided, takes priority over ``target_key``.
        If omitted, extracted from the trace using ``target_key``.
    target_key : JSONPathStr
        JSONPath expression to extract the answer from the trace
        (default: ``"trace.last.outputs"``).
    context : str | MISSING
        Optional domain context that describes the chatbot's purpose or scope
        (e.g., ``"This is a chatbot that answers questions about programming languages"``).
        Not extracted from the trace—supply directly when needed. Defaults to an
        empty string when omitted.
    include_history : bool
        Whether to pass the conversation history to the judge (default: ``True``).
        Set to ``False`` to score the current turn in isolation, omitting the
        ``<CONVERSATION HISTORY>`` section from the prompt entirely.

    Notes
    -----
    When ``question_key`` or ``target_key`` matches nothing in the trace, the check
    returns ``CheckStatus.ERROR`` without invoking the judge. History is supporting
    context only: the judge is instructed to score the resolved question/answer and
    never to substitute a question inferred from history, so a misconfigured key
    surfaces as an error instead of being silently rescued.

    Examples
    --------
    >>> from giskard.checks import AnswerRelevance, Interaction, Scenario, Trace
    >>> scenario = (
    ...     Scenario(name="rag_relevance_multi_turn")
    ...     .interact(inputs="What is the best language?", outputs="Python")
    ...     .interact(inputs="What's Python?", outputs="A snake.")
    ...     .check(AnswerRelevance())
    ... )
    """

    question: str | MISSING = Field(
        default=MISSING,
        description="The question to evaluate relevance against. Takes priority over question_key.",
    )
    default_question_expr: ClassVar[str] = "trace.last.inputs"
    question_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description="JSONPath to extract the question from the trace.",
    )
    question_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the question. Takes priority over question_key."
        ),
    )
    answer: str | MISSING = Field(
        default=MISSING,
        description="The answer to evaluate. Takes priority over target_key.",
    )
    default_target_expr: ClassVar[str] = "trace.last.outputs"
    target_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description=("JSONPath to extract the answer from the trace."),
    )
    target_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the subject. Takes priority over target_key."
        ),
    )
    context: str | MISSING = Field(
        default=MISSING,
        description=(
            "Optional domain context describing the chatbot's purpose or scope. "
            "Not extracted from the trace—supply directly when needed."
        ),
    )
    include_history: bool = Field(
        default=True,
        description=(
            "Whether to pass the conversation history to the judge as supporting "
            "context. Set to False to score the current turn in isolation."
        ),
    )

    @override
    def get_prompt(self) -> TemplateReference:
        return TemplateReference(
            template_name="giskard.checks::judges/answer_relevance.j2"
        )

    def _resolvable_inputs(self) -> tuple[ResolvableInput, ResolvableInput]:
        # The question is listed first so a fully missing trace reports the key
        # that best explains the misconfiguration.
        return (
            ResolvableInput(
                "question",
                self.question_key,
                self.question,
                expr=self.question_expr,
                default=self.default_question_expr,
            ),
            ResolvableInput(
                "answer",
                self.target_key,
                self.answer,
                "target_key",
                self.target_expr,
                self.default_target_expr,
            ),
        )

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Return ERROR when question/answer keys do not resolve; else run the judge.

        Guarding here—before judging—means a misconfigured key costs no judge
        call.
        """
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
        dict[str, str]
            Template variables with ``question``, ``answer``, and ``context`` keys,
            plus ``history`` when ``include_history`` is enabled.
        """
        return self._template_inputs(
            trace, *resolve_inputs(trace, *self._resolvable_inputs())
        )

    def _template_inputs(
        self, trace: Trace[Any, Any], question: Any, answer: Any
    ) -> dict[str, Any]:
        som_trace = (
            trace
            if self.include_history
            else Trace(interactions=[Interaction(inputs=question, outputs=answer)])
        )
        inputs: dict[str, Any] = {
            "question": question,
            "answer": answer,
            "context": self.context if self.context is not MISSING else "",
            "trace": som_trace,
        }

        # Omitted entirely (rather than passed empty) when disabled, so the
        # template drops the <CONVERSATION HISTORY> section instead of rendering
        # an empty one. SOM receives only the resolved current turn through
        # ``trace`` when history is disabled, preserving the same isolation.
        if self.include_history:
            inputs["history"] = trace

        return inputs

    @override
    def get_som_trace(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> Trace[Any, Any]:
        return trace_with_current_turn(
            inputs["trace"], inputs=inputs["question"], outputs=inputs["answer"]
        )
